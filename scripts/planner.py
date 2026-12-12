"""High-level planners that choose the instruction sent to the low-level VLA.

The low-level policy (OpenVLA Base or v3) is unchanged. A planner only decides,
every ``plan_every`` control steps, which sub-instruction the policy receives.

Every planner shares one state machine. What differs is how the current scene
is classified into one of four labels:

    A  the gripper is not holding the object
    B  the gripper holds the object, not yet above the target
    C  the gripper holds the object above the target
    D  the object rests on the target

``OraclePlanner`` reads privileged simulator state (upper bound).
``VLMPlanner`` asks a vision-language model about the camera image only.

This module only needs the standard library; ``requests`` and ``PIL`` are
imported lazily by the VLM client.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ("A", "B", "C", "D")
GRASP, PLACE, RELEASE, MOVE = "grasp", "place", "release", "move"
OPEN_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

# Measured on this machine (scripts/calibrate_jacobian.py, WidowX + T2 seed 2220):
# a unit xyz command in the env action moves the TCP by J @ command in the world frame.
# The reach primitive inverts it to servo on privileged poses.
ACTION_TO_WORLD = (
    (-0.473, 0.061, 0.052),
    (0.032, -0.391, 0.021),
    (0.080, -0.039, 0.556),
)


def _inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return (
        ((e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det),
        ((f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det),
        ((d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det),
    )


def _mat_vec(m, v):
    return [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]]


WORLD_TO_ACTION = _inv3(ACTION_TO_WORLD)


@dataclass
class TaskPlan:
    obj: str
    target: str
    grasp: str
    place: str
    release: str
    over_target_xy: float = 0.05

    def instruction(self, phase: str) -> str:
        return {GRASP: self.grasp, PLACE: self.place, RELEASE: self.release}[phase]


def load_plans(path: Path) -> dict[str, TaskPlan]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {task: TaskPlan(**cfg) for task, cfg in payload["tasks"].items()}


def load_probe(path: Path) -> dict:
    """Candidate wordings per phase, as used by the skill-probe and the SayCan planner."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload.get("probe_candidates", {})


# --------------------------------------------------------------------------- #
# Scene classifiers
# --------------------------------------------------------------------------- #


def oracle_label(sim: dict, plan: TaskPlan) -> str:
    """Map privileged simulator signals to a scene label."""
    if sim.get("src_on_target"):
        return "D"
    if sim.get("is_src_obj_grasped"):
        dist = sim.get("src_tgt_xy_dist")
        if dist is not None and dist < plan.over_target_xy:
            return "C"
        return "B"
    return "A"


VLM_PROMPT = (
    "You see a WidowX robot arm on a table. The task is: {task}.\n"
    "Which option best describes the image?\n"
    "A) The gripper is not holding the {obj}.\n"
    "B) The gripper is holding the {obj}, but it is not above the {target}.\n"
    "C) The gripper is holding the {obj} directly above the {target}.\n"
    "D) The {obj} is resting on the {target}.\n"
    "Answer with a single letter."
)


def parse_label(text: str) -> str | None:
    match = re.search(r"\b([ABCD])\b", text.strip().upper())
    return match.group(1) if match else None


class VLMClient:
    """Minimal OpenAI-compatible chat-completions client with one image."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    @staticmethod
    def encode_png(image) -> str:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(image).convert("RGB").save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def ask(self, image, prompt: str) -> str:
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 8,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + self.encode_png(image)}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        response = requests.post(self.base_url + "/chat/completions", json=body, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------- #
# Planners
# --------------------------------------------------------------------------- #


@dataclass
class Decision:
    instruction: str
    phase: str | None = None
    checked: bool = False
    label: str | None = None
    oracle_label: str | None = None
    raw_answer: str | None = None
    latency: float | None = None
    release_primitive: bool = False
    # Scripted 7-D env action. When set, the evaluator skips the VLA query for this step.
    action: list | None = None


class FlatPlanner:
    """Original behaviour: always send the environment instruction."""

    name = "flat"

    def reset(self, task: str, env_instruction: str) -> None:
        self.env_instruction = env_instruction

    def step(self, step: int, image, sim: dict) -> Decision:
        return Decision(instruction=self.env_instruction)

    def stats(self) -> dict:
        return {}


class FixedPlanner(FlatPlanner):
    """Always send one given instruction. Used to probe sub-instructions."""

    name = "fixed"

    def __init__(self, instruction: str):
        self.instruction = instruction

    def step(self, step: int, image, sim: dict) -> Decision:
        return Decision(instruction=self.instruction)


@dataclass
class _Counters:
    checks: int = 0
    switches: int = 0
    regrasps: int = 0
    agree: int = 0
    vlm_calls: int = 0
    vlm_parse_failures: int = 0
    vlm_errors: int = 0
    vlm_latency: list = field(default_factory=list)
    release_primitive_steps: int = 0


class HierarchicalPlanner:
    """grasp -> place -> release state machine driven by scene labels."""

    name = "hierarchical"

    def __init__(self, plans: dict[str, TaskPlan], plan_every: int = 5, use_release: bool = True,
                 release_mode: str = "instruction", grasp_uses_env: bool = False, confirm: int = 1):
        if release_mode not in ("instruction", "primitive"):
            raise ValueError(release_mode)
        self.plans = plans
        self.plan_every = max(1, plan_every)
        self.use_release = use_release
        self.release_mode = release_mode
        # v2 design: during the grasp phase keep the instruction the environment gave.
        # Replacing it with "pick up the X" lowered the grasp rate on the development seeds.
        self.grasp_uses_env = grasp_uses_env
        # Number of consecutive identical labels needed before a phase change. A scene
        # label that flips for one check (common with the VLM) is then ignored.
        self.confirm = max(1, confirm)

    def reset(self, task: str, env_instruction: str) -> None:
        self.plan = self.plans[task]
        self.env_instruction = env_instruction
        self.phase = GRASP
        self.last_label = None
        self.pending = None
        self.votes = 0
        self.c = _Counters()

    def current_instruction(self) -> str:
        if self.grasp_uses_env and self.phase == GRASP:
            return self.env_instruction
        return self.plan.instruction(self.phase)

    def classify(self, image, sim: dict) -> tuple[str | None, dict]:
        raise NotImplementedError

    def transition(self, label: str | None) -> None:
        if label is None or label == "D":
            self.pending, self.votes = None, 0
            return
        if label == "A":
            # Losing the object is a recovery event: act on it at once.
            self.pending, self.votes = None, 0
        else:
            if label == self.pending:
                self.votes += 1
            else:
                self.pending, self.votes = label, 1
            if self.votes < self.confirm:
                return
        old = self.phase
        if label == "A":
            if old in (PLACE, RELEASE):
                self.c.regrasps += 1
            self.phase = GRASP
        elif label == "B":
            self.phase = PLACE
        elif label == "C":
            self.phase = RELEASE if self.use_release else PLACE
        if self.phase != old:
            self.c.switches += 1

    def step(self, step: int, image, sim: dict) -> Decision:
        checked = step % self.plan_every == 0
        label = truth = None
        extra = {}
        if checked:
            self.c.checks += 1
            truth = oracle_label(sim, self.plan)
            label, extra = self.classify(image, sim)
            if label == truth:
                self.c.agree += 1
            self.transition(label)
            self.last_label = label
        primitive = self.phase == RELEASE and self.release_mode == "primitive"
        if primitive:
            self.c.release_primitive_steps += 1
        return Decision(
            instruction=self.current_instruction(),
            phase=self.phase,
            checked=checked,
            label=label,
            oracle_label=truth,
            raw_answer=extra.get("raw"),
            latency=extra.get("latency"),
            release_primitive=primitive,
        )

    def stats(self) -> dict:
        c = self.c
        out = {
            "plan_checks": c.checks,
            "phase_switches": c.switches,
            "regrasps": c.regrasps,
            "label_agreement": round(c.agree / c.checks, 4) if c.checks else None,
            "release_primitive_steps": c.release_primitive_steps,
        }
        if c.vlm_calls:
            out.update(
                vlm_calls=c.vlm_calls,
                vlm_parse_failures=c.vlm_parse_failures,
                vlm_errors=c.vlm_errors,
                vlm_latency_mean=round(sum(c.vlm_latency) / len(c.vlm_latency), 3) if c.vlm_latency else None,
            )
        return out


class OraclePlanner(HierarchicalPlanner):
    name = "oracle"

    def classify(self, image, sim: dict):
        return oracle_label(sim, self.plan), {}


class VLMPlanner(HierarchicalPlanner):
    """Scene label comes from a VLM that sees only the camera image.

    On an error or an unparseable answer the planner keeps its current phase,
    so a bad VLM call never crashes an episode.
    """

    name = "vlm"

    def __init__(self, plans, client: VLMClient, **kwargs):
        super().__init__(plans, **kwargs)
        self.client = client

    def classify(self, image, sim: dict):
        prompt = VLM_PROMPT.format(task=self.env_instruction, obj=self.plan.obj, target=self.plan.target)
        self.c.vlm_calls += 1
        started = time.time()
        try:
            raw = self.client.ask(image, prompt)
        except Exception as exc:  # network / server errors are logged, not fatal
            self.c.vlm_errors += 1
            return None, {"raw": f"ERROR {type(exc).__name__}: {exc}", "latency": round(time.time() - started, 3)}
        latency = round(time.time() - started, 3)
        self.c.vlm_latency.append(latency)
        label = parse_label(raw)
        if label is None:
            self.c.vlm_parse_failures += 1
        return label, {"raw": raw, "latency": latency}


class ReachPlanner:
    """Hybrid: grasp with the VLA, then servo the held object to the target and open.

    The grasp phase sends the environment instruction to the policy unchanged. Once
    ``is_src_obj_grasped`` is true, the transport and release are scripted from
    privileged poses (object and target), so this measures the value of a hand-written
    transport skill on top of the learned grasping policy - it is not a VLA planner.
    """

    name = "reach"

    def __init__(self, plans: dict[str, TaskPlan], tol: float = 0.02, max_step: float = 0.015,
                 gain: float = 1.0, lift: float = 0.02, release_steps: int = 8,
                 gate: str = "truth", client: "VLMClient | None" = None, check_every: int = 5,
                 vlm_confirm: int = 2, geometry: bool = True):
        self.plans = plans
        self.tol = tol
        self.max_step = max_step
        self.gain = gain
        self.lift = lift
        self.release_steps = max(1, release_steps)
        # gate="truth"  : release when the privileged xy error is below tol (upper bound)
        # gate="vlm"    : release when a vision-language model says the object is over the
        #                 target, twice in a row (no privileged state in that decision)
        self.gate = gate
        self.client = client
        self.check_every = max(1, check_every)
        self.vlm_confirm = max(1, vlm_confirm)
        # When true, the carry height and the release tolerance are derived from the
        # target's bounding box (task-independent) instead of the constants below.
        self.geometry = geometry

    def reset(self, task: str, env_instruction: str) -> None:
        self.plan = self.plans[task]
        self.env_instruction = env_instruction
        self.phase = GRASP
        self.release_left = 0
        self.last_err_xy = None
        self.over_votes = 0
        self.c = {"switches": 0, "regrasps": 0, "servo_steps": 0, "release_steps": 0,
                  "vlm_calls": 0, "vlm_yes": 0, "vlm_errors": 0, "vlm_latency": []}

    def _ask_over_target(self, image, step: int) -> bool | None:
        """A/B forced choice; returns True when the object is judged over the target.

        The wording matters a lot: asking "is it above the basket" fails on frames where
        the object is lifted 12 cm and projects high in the image (1/12 correct), while
        telling the model to ignore the height answers correctly (12/12 on the same
        frames, 0/14 on far frames).
        """
        prompt = (f"The gripper holds the {self.plan.obj}. Ignoring how high it is, is the "
                  f"{self.plan.obj} horizontally above the {self.plan.target}? "
                  f"Answer A (yes) or B (no).")
        started = time.time()
        try:
            answer = self.client.ask(image, prompt)
        except Exception:
            self.c["vlm_errors"] += 1
            return None
        self.c["vlm_calls"] += 1
        self.c["vlm_latency"].append(round(time.time() - started, 3))
        over = answer.strip().upper().startswith("A")
        self.c["vlm_yes"] += int(over)
        return over

    def step(self, step: int, image, sim: dict) -> Decision:
        grasped = bool(sim.get("is_src_obj_grasped"))
        on_target = bool(sim.get("src_on_target"))
        src = sim.get("src_pos")
        tgt = sim.get("tgt_pos")

        if self.phase == GRASP:
            if not grasped:
                return Decision(instruction=self.env_instruction, phase=GRASP)
            self.phase, self.c["switches"] = MOVE, self.c["switches"] + 1

        if self.phase == MOVE:
            if not grasped and not on_target:
                # lost the object on the way: go back to the learned grasp policy
                self.c["regrasps"] += 1
                self.c["switches"] += 1
                self.phase = GRASP
                return Decision(instruction=self.env_instruction, phase=GRASP)
            if src is None or tgt is None:
                return Decision(instruction=self.plan.place, phase=MOVE)
            err = [tgt[0] - src[0], tgt[1] - src[1], tgt[2] + self.lift - src[2]]
            # Geometry mode: carry height and placement tolerance come from the target's
            # bounding box instead of per-task constants.
            if self.geometry and sim.get("carry_z") is not None:
                err[2] = sim["carry_z"] - src[2]
            tol = sim.get("place_tol") if (self.geometry and sim.get("place_tol") is not None) else self.tol
            self.last_err_xy = math.hypot(err[0], err[1])
            if self.gate == "truth":
                release = self.last_err_xy <= tol
            else:
                release = False
                if self.client is not None and step % self.check_every == 0:
                    over = self._ask_over_target(image, step)
                    self.over_votes = self.over_votes + 1 if over else 0
                    release = self.over_votes >= self.vlm_confirm
            if release:
                self.c["switches"] += 1
                self.phase = RELEASE
                self.release_left = self.release_steps
                self.c["release_steps"] += 1
                return Decision(instruction=self.plan.release, phase=RELEASE, action=list(OPEN_ACTION))
            # Lift first: translating while still low drags the object into the basket
            # rim and the arm stalls (measured: failures stopped at 4-7 cm of lift,
            # successes at 12 cm). Only move sideways once the carry height is reached.
            if err[2] > 0.01:
                world = [0.0, 0.0, err[2] * self.gain]
            else:
                world = [err[0] * self.gain, err[1] * self.gain, err[2] * self.gain]
            norm = math.sqrt(sum(v * v for v in world))
            if norm > self.max_step:
                world = [v * self.max_step / norm for v in world]
            cmd = _mat_vec(WORLD_TO_ACTION, world)
            cmd = [max(-0.05, min(0.05, v)) for v in cmd]
            self.c["servo_steps"] += 1
            return Decision(instruction=self.plan.place, phase=MOVE,
                            action=[cmd[0], cmd[1], cmd[2], 0.0, 0.0, 0.0, -1.0])

        # RELEASE: hold still with the gripper open, then re-grasp if nothing landed
        if on_target:
            self.release_left = self.release_steps
            self.c["release_steps"] += 1
            return Decision(instruction=self.plan.release, phase=RELEASE, action=list(OPEN_ACTION))
        if self.release_left > 0:
            self.release_left -= 1
            self.c["release_steps"] += 1
            return Decision(instruction=self.plan.release, phase=RELEASE, action=list(OPEN_ACTION))
        self.phase = GRASP
        self.c["switches"] += 1
        self.c["regrasps"] += 1
        return Decision(instruction=self.env_instruction, phase=GRASP)

    def stats(self) -> dict:
        c = self.c
        out = {
            "plan_checks": c["servo_steps"] + c["release_steps"],
            "phase_switches": c["switches"],
            "regrasps": c["regrasps"],
            "release_primitive_steps": c["release_steps"],
            "servo_steps": c["servo_steps"],
        }
        if c["vlm_calls"]:
            out.update(
                vlm_calls=c["vlm_calls"],
                vlm_yes=c["vlm_yes"],
                vlm_errors=c["vlm_errors"],
                vlm_latency_mean=round(sum(c["vlm_latency"]) / len(c["vlm_latency"]), 3) if c["vlm_latency"] else None,
            )
        return out


class SayCanPlanner:
    """Mini SayCan: a language model scores candidate skill wordings each check.

    The score is multiplied by an affordance term taken from privileged state
    (is the object held, is it over the target), standing in for SayCan's learned value
    function. The language half - which wording to send - is the part this measures.
    """

    name = "saycan"

    def __init__(self, plans: dict[str, TaskPlan], client: "VLMClient", probe: dict,
                 plan_every: int = 5, use_release: bool = True,
                 mode: str = "single", inertia: float = 1.3):
        self.plans = plans
        self.client = client
        self.probe = probe
        self.plan_every = max(1, plan_every)
        self.use_release = use_release
        # single    : one 0-100 score per candidate (first attempt)
        # inertia   : same scores, but keep the current instruction unless a challenger
        #             beats it by `inertia`; counters the model's bias to switch wording
        # two_term  : SayCan's two factors - "does it help finish the task" x
        #             "does it make sense right now" - asked in one call
        if mode not in ("single", "inertia", "two_term", "llm_only"):
            raise ValueError(mode)
        self.mode = mode
        self.inertia = inertia

    def reset(self, task: str, env_instruction: str) -> None:
        self.plan = self.plans[task]
        self.env_instruction = env_instruction
        self.task = task
        self.skills = []  # [(text, kind)]
        for text in self.probe[task]["grasp"]:
            self.skills.append((text, GRASP))
        for text in self.probe[task]["place"]:
            self.skills.append((text, PLACE))
        if self.use_release:
            for text in self.probe[task]["release"]:
                self.skills.append((text, RELEASE))
        # the environment instruction itself is a candidate, as it is what the policy
        # was trained on; SayCan would score it alongside the decomposed skills
        if all(text != env_instruction for text, _ in self.skills):
            self.skills.append((env_instruction, PLACE))
        self.current = env_instruction
        self.current_kind = PLACE
        self.calls = 0
        self.errors = 0
        self.scores = {}
        self.picks = []

    @staticmethod
    def _affordance(kind: str, grasped: bool, above: bool) -> float:
        """Hand-written stand-in for the learned value function."""
        if kind == GRASP:
            return 1.0 if not grasped else 0.15
        if kind == PLACE:
            return 1.0 if grasped else 0.30
        return (1.0 if grasped else 0.0) * (0.6 + 0.4 * float(above))

    def _score(self, state_text: str) -> dict[int, tuple[float, float]]:
        """Return {index: (task_score, now_score)}; in single mode both are the same."""
        listing = "\n".join(f"{i + 1}. {text}" for i, (text, _) in enumerate(self.skills))
        if self.mode == "two_term":
            prompt = (
                f"You control a WidowX robot arm. The whole task is: {self.env_instruction}.\n"
                f"Current state: {state_text}.\n"
                f"For each candidate instruction give two numbers from 0 to 100:\n"
                f"  the first is how much it helps complete the whole task,\n"
                f"  the second is how much sense it makes right now in this state.\n"
                f"Answer one line per candidate as 'index: task, now'.\n{listing}"
            )
        else:
            prompt = (
                f"You control a WidowX robot arm. The task is: {self.env_instruction}.\n"
                f"Current state: {state_text}.\n"
                f"Score each candidate instruction from 0 to 100 by how much it advances the task "
                f"right now. Answer one line per candidate as 'index: score'.\n{listing}"
            )
        raw = self.client.ask(self._blank_image(), prompt)
        out = {}
        for line in raw.replace(";", "\n").splitlines():
            pair = re.match(r"\s*(\d+)\s*[:：]\s*(\d+(?:\.\d+)?)\s*[,/ ]\s*(\d+(?:\.\d+)?)", line)
            if pair:
                out[int(pair.group(1)) - 1] = (float(pair.group(2)), float(pair.group(3)))
                continue
            single = re.match(r"\s*(\d+)\s*[:：]\s*(\d+(?:\.\d+)?)", line)
            if single:
                value = float(single.group(2))
                out[int(single.group(1)) - 1] = (value, value)
        return out

    @staticmethod
    def _blank_image():
        import numpy as np

        return np.zeros((64, 64, 3), dtype="uint8")

    def step(self, step: int, image, sim: dict) -> Decision:
        grasped = bool(sim.get("is_src_obj_grasped"))
        above = bool(sim.get("src_on_target")) or (
            sim.get("src_tgt_xy_dist") is not None and sim["src_tgt_xy_dist"] < 0.08)
        if step % self.plan_every == 0:
            state = ("the gripper is holding the object above the target" if grasped and above else
                     "the gripper is holding the object" if grasped else
                     "the gripper is not holding anything")
            try:
                self.calls += 1
                scores = self._score(state)
            except Exception:
                self.errors += 1
                scores = {}
            values = []
            for i, (text, kind) in enumerate(self.skills):
                task_s, now_s = scores.get(i, (50.0, 50.0))
                score = (task_s / 100.0) * (now_s / 100.0) * 100.0 if self.mode == "two_term" else task_s
                # llm_only drops the phase coefficient entirely: the language model's
                # ranking is the whole policy (nothing filters by "can this be done now").
                weight = 1.0 if self.mode == "llm_only" else self._affordance(kind, grasped, above)
                values.append((score * weight, text, kind))
            values.sort(key=lambda item: item[0], reverse=True)
            best_value, best_text, best_kind = values[0]
            if self.mode == "inertia":
                current_value = next((v for v, t, _ in values if t == self.current), 0.0)
                keep = best_value <= current_value * self.inertia
            else:
                keep = False
            if not keep:
                self.current, self.current_kind = best_text, best_kind
            self.picks.append({"step": step, "instruction": self.current, "kind": self.current_kind,
                               "kept": keep, "top": best_text, "top_value": round(best_value, 1)})
        return Decision(instruction=self.current, phase=self.current_kind, checked=step % self.plan_every == 0)

    def stats(self) -> dict:
        kinds = [p["kind"] for p in self.picks]
        return {
            "plan_checks": self.calls,
            "phase_switches": sum(1 for a, b in zip(kinds, kinds[1:]) if a != b),
            "vlm_calls": self.calls,
            "vlm_errors": self.errors,
            "saycan_picks": json.dumps(self.picks[:40], ensure_ascii=False),
        }
