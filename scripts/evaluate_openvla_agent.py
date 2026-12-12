"""Closed-loop SimplerEnv WidowX evaluation with a high-level planner.

Same protocol as scripts/evaluate_openvla_widowx.py (image resize, action
conversion, 5 Hz, 60-step cap, native success). The only addition is that a
planner chooses, every --plan-every steps, which instruction the OpenVLA
server receives. The OpenVLA server itself is unchanged.

Planners:
  flat    always the environment instruction (identical to the B-class run)
  fixed   always --instruction (sub-instruction probe)
  oracle  grasp/place/release state machine on privileged simulator signals
  vlm     same state machine, scene label from a VLM that sees only the image

Run in the simpler_env environment while scripts/serve_openvla.py is serving.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Importing the B-class evaluator also sets DISPLAY / VK_ICD_FILENAMES and
# hides the GPU from TensorFlow, exactly as in the formal run.
from evaluate_openvla_widowx import (  # noqa: E402
    MODEL_SEED,
    REPO_ROOT,
    TASKS,
    bridge_action_to_widowx,
    json_default,
    load_states,
    query_action,
    resize_for_openvla,
)

import mediapy as media  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402
import simpler_env  # noqa: E402
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict  # noqa: E402

from planner import (  # noqa: E402
    FixedPlanner,
    FlatPlanner,
    OraclePlanner,
    ReachPlanner,
    SayCanPlanner,
    VLMClient,
    VLMPlanner,
    load_plans,
    load_probe,
)

SIM_KEYS = ("is_src_obj_grasped", "consecutive_grasp", "src_on_target", "moved_correct_obj", "moved_wrong_obj")
# Bridge gripper convention after bridge_action_to_widowx: +1 open, -1 closed.
RELEASE_ACTION = np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:8000")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-label", required=True, help="e.g. base or v3")
    p.add_argument("--planner", choices=("flat", "fixed", "oracle", "vlm", "reach", "saycan"), required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-episode-steps", type=int, default=60)
    p.add_argument("--control-freq", type=int, default=5)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--eval-config", type=Path, default=REPO_ROOT / "config" / "eval_states_b.json",
                   help="defaults to the DEVELOPMENT seeds; pass the agent formal list for the final run")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--plans", type=Path, default=REPO_ROOT / "config" / "agent_plans.json")
    p.add_argument("--plan-every", type=int, default=5, help="control steps between planner checks")
    p.add_argument("--no-release", action="store_true", help="two phases only: grasp -> place")
    p.add_argument("--release-mode", choices=("instruction", "primitive"), default="instruction",
                   help="primitive = scripted 'hold still and open gripper' skill instead of a VLA instruction")
    p.add_argument("--instruction", help="instruction for --planner fixed")
    p.add_argument("--grasp-instruction", help="override the grasp sub-instruction for every task run")
    p.add_argument("--place-instruction", help="override the place sub-instruction for every task run")
    p.add_argument("--release-instruction", help="override the release sub-instruction for every task run")
    p.add_argument("--vlm-url", default=os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8001/v1"))
    p.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "Qwen2.5-VL-7B-Instruct"))
    p.add_argument("--gripper-mode", choices=("threshold", "latch"), default="threshold",
                   help="threshold = B-class rule (open iff raw >= 0.5); latch = debounce open/close flips")
    p.add_argument("--latch-close-steps", type=int, default=5,
                   help="latch: after a close command the gripper stays closed at least this many steps")
    p.add_argument("--latch-open-steps", type=int, default=2,
                   help="latch: a closed gripper reopens only after this many consecutive open predictions")
    p.add_argument("--close-threshold", type=float, default=None,
                   help="close iff P(close) >= this (needs scripts/serve_openvla_ext.py); default = argmax rule")
    p.add_argument("--grasp-env", action="store_true",
                   help="planner v2: during the grasp phase keep the environment instruction instead of "
                        "'pick up the X' (the sub-instruction lowered the grasp rate on the dev seeds)")
    p.add_argument("--confirm", type=int, default=1,
                   help="consecutive identical scene labels required before a phase change (2 debounces the VLM)")
    p.add_argument("--reach-tol", type=float, default=0.02, help="reach: xy distance (m) at which to open the gripper")
    p.add_argument("--reach-step", type=float, default=0.015, help="reach: max world-frame step per control step (m)")
    p.add_argument("--reach-gain", type=float, default=1.0, help="reach: proportional gain on the pose error")
    p.add_argument("--reach-lift", type=float, default=0.02, help="reach: height above the target kept while carrying (m)")
    p.add_argument("--reach-release-steps", type=int, default=8, help="reach: steps to hold the gripper open")
    p.add_argument("--reach-gate", choices=("truth", "vlm"), default="truth",
                   help="reach: who decides that the object is over the target - privileged distance "
                        "(upper bound) or the vision-language model (learned decision)")
    p.add_argument("--vlm-confirm", type=int, default=2,
                   help="reach+vlm: consecutive 'over the target' answers required before releasing")
    p.add_argument("--no-reach-geometry", dest="reach_geometry", action="store_false",
                   help="reach: use the fixed --reach-lift/--reach-tol instead of deriving them "
                        "from the target's bounding box")
    p.add_argument("--saycan-mode", choices=("single", "inertia", "two_term", "llm_only"), default="single",
                   help="saycan: single score / keep current unless clearly beaten / two factors / "
                        "no phase coefficient (pure language ranking)")
    p.add_argument("--saycan-inertia", type=float, default=1.3,
                   help="saycan inertia mode: a challenger must beat the current instruction by this factor")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--dump-hover-dir", type=Path, default=None,
                   help="save frames where the scripted transport is hovering over the target "
                        "(for debugging the VLM release gate)")
    return p.parse_args()


def query_action_ext(server: str, image: np.ndarray, instruction: str) -> tuple[np.ndarray, float | None]:
    """Like query_action, but also returns P(close) when the server provides it."""
    import base64

    image = np.ascontiguousarray(image, dtype=np.uint8)
    response = requests.post(
        server.rstrip("/") + "/",
        json={"image": base64.b64encode(image.tobytes()).decode("ascii"), "shape": list(image.shape),
              "instruction": instruction},
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return np.asarray(payload["action"], dtype=np.float64), payload.get("p_close")


class GripperLatch:
    """Debounce the binarised gripper command. +1 open, -1 closed (after bridge_action_to_widowx)."""

    def __init__(self, close_steps: int, open_steps: int):
        self.close_steps = max(1, close_steps)
        self.open_steps = max(1, open_steps)
        self.reset()

    def reset(self) -> None:
        self.state = 1.0
        self.closed_for = 0
        self.open_votes = 0

    def __call__(self, cmd: float) -> float:
        if self.state > 0:
            if cmd < 0:
                self.state, self.closed_for, self.open_votes = -1.0, 1, 0
            return self.state
        self.closed_for += 1
        self.open_votes = self.open_votes + 1 if cmd > 0 else 0
        if self.closed_for > self.close_steps and self.open_votes >= self.open_steps:
            self.state, self.open_votes = 1.0, 0
        return self.state

    def force_open(self) -> None:
        self.reset()


def build_planner(args):
    if args.planner == "flat":
        return FlatPlanner()
    if args.planner == "fixed":
        if not args.instruction:
            raise SystemExit("--planner fixed needs --instruction")
        return FixedPlanner(args.instruction)
    plans = load_plans(args.plans)
    for plan in plans.values():
        if args.grasp_instruction:
            plan.grasp = args.grasp_instruction
        if args.place_instruction:
            plan.place = args.place_instruction
        if args.release_instruction:
            plan.release = args.release_instruction
    kwargs = dict(plan_every=args.plan_every, use_release=not args.no_release, release_mode=args.release_mode,
                  grasp_uses_env=args.grasp_env, confirm=args.confirm)
    if args.planner == "saycan":
        client = VLMClient(args.vlm_url, args.vlm_model, api_key=os.environ.get("VLM_API_KEY", ""))
        return SayCanPlanner(plans, client, load_probe(args.plans), plan_every=args.plan_every,
                             use_release=not args.no_release, mode=args.saycan_mode,
                             inertia=args.saycan_inertia)
    if args.planner == "reach":
        client = None
        if args.reach_gate == "vlm":
            client = VLMClient(args.vlm_url, args.vlm_model, api_key=os.environ.get("VLM_API_KEY", ""))
        return ReachPlanner(plans, tol=args.reach_tol, max_step=args.reach_step, gain=args.reach_gain,
                            lift=args.reach_lift, release_steps=args.reach_release_steps,
                            gate=args.reach_gate, client=client, check_every=args.plan_every,
                            vlm_confirm=args.vlm_confirm, geometry=args.reach_geometry)
    if args.planner == "oracle":
        return OraclePlanner(plans, **kwargs)
    # The API key is read from the environment only, never from the command line or logs.
    client = VLMClient(args.vlm_url, args.vlm_model, api_key=os.environ.get("VLM_API_KEY", ""))
    return VLMPlanner(plans, client, **kwargs)


def sim_signals(env, info: dict) -> dict:
    """Privileged state. Logged for every planner; only OraclePlanner acts on it."""
    sig = {key: bool(info.get(key, False)) for key in SIM_KEYS}
    sig["src_tgt_xy_dist"] = None
    sig["src_z_minus_tgt_z"] = None
    u = env.unwrapped
    sig["tcp_obj_dist"] = None
    sig["src_pos"] = sig["tgt_pos"] = None
    try:
        src = np.asarray(u.source_obj_pose.p, dtype=np.float64)
        tgt = np.asarray(u.target_obj_pose.p, dtype=np.float64)
        sig["src_tgt_xy_dist"] = float(np.linalg.norm(src[:2] - tgt[:2]))
        sig["src_z_minus_tgt_z"] = float(src[2] - tgt[2])
        sig["tcp_obj_dist"] = float(np.linalg.norm(np.asarray(u.tcp.pose.p, dtype=np.float64) - src))
        sig["src_pos"] = [float(v) for v in src]
        sig["tgt_pos"] = [float(v) for v in tgt]
        # Geometry of the target and the carried object, so the transport skill does not
        # need per-task constants: carry the object so its bottom clears the target's top.
        sizes = np.asarray(u.episode_model_bbox_sizes, dtype=np.float64)
        if sizes.shape == (2, 3):
            obj_half_h = abs(float(sizes[0, 2])) / 2.0
            tgt_half_h = abs(float(sizes[1, 2])) / 2.0
            tgt_xy = min(abs(float(sizes[1, 0])), abs(float(sizes[1, 1])))
            sig["carry_z"] = float(tgt[2] + tgt_half_h + obj_half_h + 0.06)
            sig["place_tol"] = float(np.clip(0.25 * tgt_xy, 0.015, 0.05))
            sig["target_size"] = [abs(float(v)) for v in sizes[1]]
    except Exception:
        pass
    return sig


def run_episode(env, args, planner, task: str, episode_id: int, env_seed: int) -> dict:
    started = time.time()
    obs, reset_info = env.reset(seed=env_seed)
    env_instruction = env.get_language_instruction()
    planner.reset(task, env_instruction)
    image = get_image_from_maniskill2_obs_dict(env, obs)
    frames = [image]
    info: dict = {}
    sim = sim_signals(env, info)
    executed, step_log = [], []
    success = truncated = False
    error = ""
    first_grasp_step = None
    instructions_used: dict[str, int] = {}
    latch = GripperLatch(args.latch_close_steps, args.latch_open_steps) if args.gripper_mode == "latch" else None
    try:
        for step in range(args.max_episode_steps):
            decision = planner.step(step, image, sim)
            instructions_used[decision.instruction] = instructions_used.get(decision.instruction, 0) + 1
            raw_gripper_cmd = p_close = None
            if decision.action is not None:  # scripted step (reach primitive)
                env_action = np.asarray(decision.action, dtype=np.float64)
                if latch is not None and env_action[6] > 0:
                    latch.force_open()
            elif decision.release_primitive:
                env_action = RELEASE_ACTION.copy()
                if latch is not None:
                    latch.force_open()
            else:
                raw, p_close = query_action_ext(args.server, resize_for_openvla(image, args.image_size),
                                                decision.instruction)
                env_action = bridge_action_to_widowx(raw)
                if args.close_threshold is not None:
                    if p_close is None:
                        raise RuntimeError("--close-threshold needs a server that returns p_close")
                    env_action[6] = -1.0 if p_close >= args.close_threshold else 1.0
                raw_gripper_cmd = float(env_action[6])
                if latch is not None:
                    env_action[6] = latch(raw_gripper_cmd)
            executed.append(env_action)
            obs, _reward, success, truncated, info = env.step(env_action)
            image = get_image_from_maniskill2_obs_dict(env, obs)
            frames.append(image)
            sim = sim_signals(env, info)
            if (args.dump_hover_dir is not None and decision.phase == "move"
                    and sim.get("src_tgt_xy_dist") is not None and sim["src_tgt_xy_dist"] < 0.02
                    and step % 4 == 0):
                args.dump_hover_dir.mkdir(parents=True, exist_ok=True)
                media.write_image(str(args.dump_hover_dir / f"{task}_seed_{env_seed}_step{step:02d}.png"), image)
            if sim["is_src_obj_grasped"] and first_grasp_step is None:
                first_grasp_step = step
            step_log.append(
                {
                    "step": step,
                    "phase": decision.phase,
                    "instruction": decision.instruction,
                    "checked": decision.checked,
                    "label": decision.label,
                    "oracle_label": decision.oracle_label,
                    "vlm_raw": decision.raw_answer,
                    "vlm_latency": decision.latency,
                    "release_primitive": decision.release_primitive,
                    "scripted": decision.action is not None,
                    "action": [round(float(v), 5) for v in env_action],
                    "gripper_cmd": float(env_action[6]),
                    "raw_gripper_cmd": raw_gripper_cmd,
                    "p_close": p_close,
                    "tcp_obj_dist": sim.get("tcp_obj_dist"),
                    **{f"after_{k}": v for k, v in sim.items()},
                    "success": bool(success),
                }
            )
            if success or truncated:
                break
    except Exception as exc:  # policy-side exceptions count as failures, as in the B-class run
        error = f"{type(exc).__name__}: {exc}"
        success = False
    success = bool(success)

    tag = f"{task}_seed_{env_seed}"
    steps_dir = args.output_dir / "steps"
    steps_dir.mkdir(exist_ok=True)
    with (steps_dir / f"{tag}.jsonl").open("w", encoding="utf-8") as handle:
        for row in step_log:
            handle.write(json.dumps(row, default=json_default) + "\n")
    video_path = args.output_dir / f"{tag}_success_{success}.mp4"
    if frames and not args.no_video:
        media.write_video(str(video_path), frames, fps=args.control_freq)

    acts = np.asarray(executed, dtype=np.float64) if executed else np.zeros((0, 7))
    stats = info.get("episode_stats", {}) if isinstance(info, dict) else {}
    ever_grasped = any(r["after_is_src_obj_grasped"] for r in step_log) or bool(stats.get("is_src_obj_grasped"))
    return {
        "model": args.model_label,
        "planner": planner.name,
        "gripper_mode": args.gripper_mode,
        "close_threshold": args.close_threshold,
        "task": task,
        "episode": episode_id,
        "env_seed": env_seed,
        "model_seed": MODEL_SEED,
        "env_instruction": env_instruction,
        "instructions_used": instructions_used,
        "success": success,
        "truncated": bool(truncated),
        "control_steps": int(len(acts)),
        "elapsed_seconds": round(time.time() - started, 3),
        "exception": error,
        "ever_grasped": bool(ever_grasped),
        "first_grasp_step": first_grasp_step,
        "consecutive_grasp": bool(stats.get("consecutive_grasp")),
        "src_on_target": bool(stats.get("src_on_target")),
        "moved_correct_obj": bool(stats.get("moved_correct_obj")),
        "moved_wrong_obj": bool(stats.get("moved_wrong_obj")),
        "gripper_close_fraction": float(np.mean(acts[:, 6] < 0)) if len(acts) else None,
        "mean_abs_xyz": float(np.mean(np.abs(acts[:, :3]))) if len(acts) else None,
        **planner.stats(),
        "reset_info": {key: str(value) for key, value in dict(reset_info).items()},
        "video": "" if args.no_video else str(video_path),
    }


CSV_FIELDS = [
    "model", "planner", "gripper_mode", "close_threshold", "task", "episode", "env_seed", "model_seed", "success", "control_steps", "truncated",
    "exception", "ever_grasped", "first_grasp_step", "consecutive_grasp", "src_on_target", "moved_correct_obj",
    "moved_wrong_obj", "gripper_close_fraction", "mean_abs_xyz", "plan_checks", "phase_switches", "regrasps",
    "servo_steps", "label_agreement", "release_primitive_steps", "vlm_calls", "vlm_parse_failures", "vlm_errors",
    "vlm_latency_mean", "video",
]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    requests.get(args.server, timeout=10).raise_for_status()
    planner = build_planner(args)
    states = load_states(args.eval_config, args.tasks, args.episodes)
    records = []
    for task in args.tasks:
        env = simpler_env.make(task, max_episode_steps=args.max_episode_steps, control_freq=args.control_freq)
        for episode_id, env_seed in enumerate(states[task]):
            record = run_episode(env, args, planner, task, episode_id, env_seed)
            records.append(record)
            print(json.dumps({k: record.get(k) for k in (
                "model", "planner", "task", "env_seed", "success", "ever_grasped", "control_steps",
                "regrasps", "label_agreement", "exception")}), flush=True)
        env.close()

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    summary = {
        "config": config,
        "episodes": len(records),
        "successes": sum(r["success"] for r in records),
        "by_task": {
            task: {
                "episodes": sum(r["task"] == task for r in records),
                "successes": sum(r["success"] for r in records if r["task"] == task),
                "ever_grasped": sum(r["ever_grasped"] for r in records if r["task"] == task),
            }
            for task in args.tasks
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "episodes": records}, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2, default=json_default), flush=True)


if __name__ == "__main__":
    main()
