"""Offline check: can Qwen2.5-VL answer two binary questions about the scene?

Samples frames from evaluation videos that already have step logs, asks
  Q1  is the gripper holding an object?
  Q2  is the object directly above the target?
and compares the answers with the simulator ground truth of that step.
No simulator, no policy - just the VLM, so this is cheap.
"""
import argparse
import base64
import glob
import io
import json
import os
import re
import time

import numpy as np
import requests

import mediapy as media
from PIL import Image

PROMPTS = {
    "t1": {
        "obj": "spoon",
        "target": "the light blue towel",
        "q1": ("You see a WidowX robot arm above a table. Is the robot's gripper currently holding "
               "the spoon? Answer with one word: Yes or No."),
        "q2": ("You see a WidowX robot arm, a spoon and a light blue towel on a table. Is the spoon "
               "directly above the towel, ready to be put down? Answer with one word: Yes or No."),
    },
    "t2": {
        "obj": "eggplant",
        "target": "the yellow basket",
        "q1": ("You see a WidowX robot arm above a table. Is the robot's gripper currently holding "
               "the eggplant? Answer with one word: Yes or No."),
        "q2": ("You see a WidowX robot arm, an eggplant and a yellow basket on a table. Is the eggplant "
               "directly above the basket, ready to be put in? Answer with one word: Yes or No."),
    },
}


def ask(image_url: str, prompt: str, timeout: float = 60.0) -> str:
    body = {
        "model": "Qwen2.5-VL-7B-Instruct",
        "temperature": 0,
        "max_tokens": 4,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": prompt},
        ]}],
    }
    started = time.time()
    response = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip(), time.time() - started


def yes_no(text: str):
    low = text.strip().lower()
    if re.search(r"\byes\b", low):
        return True
    if re.search(r"\bno\b", low):
        return False
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/agent_formal_v2")
    ap.add_argument("--max-episodes", type=int, default=24)
    ap.add_argument("--stride", type=int, default=12)
    args = ap.parse_args()

    pairs = []
    for video in sorted(glob.glob(os.path.join(args.root, "*", "*.mp4"))):
        tag = os.path.basename(video).replace(".mp4", "")
        # the filename embeds success; the step log has the same tag without it
        base = re.sub(r"_success_(True|False)$", "", tag)
        setting = os.path.dirname(video)
        steps = os.path.join(setting, "steps", base + ".jsonl")
        if os.path.exists(steps):
            pairs.append((video, steps))
    print(f"found {len(pairs)} episodes with video+steps", flush=True)

    rows = []
    for video, steps_path in pairs[: args.max_episodes]:
        task = "t1" if "spoon" in video else "t2"
        rows_steps = [json.loads(l) for l in open(steps_path, encoding="utf-8") if l.strip()]
        frames = media.read_video(video)
        # Sample early steps plus the last steps, where the object is near the target -
        # a uniform stride misses the only positive frames of Q2.
        n = len(rows_steps)
        picks = sorted(set(list(range(0, n, 20)) + list(range(max(0, n - 6), n))))
        for step in picks:
            frame_idx = min(step + 1, len(frames) - 1)
            image = np.asarray(frames[frame_idx])
            bio = io.BytesIO()
            Image.fromarray(image).convert("RGB").save(bio, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode()
            truth1 = bool(rows_steps[step]["after_is_src_obj_grasped"])
            dist = rows_steps[step]["after_src_tgt_xy_dist"]
            truth2 = (dist is not None and dist < 0.10) or bool(rows_steps[step]["after_src_on_target"])
            a1, t1 = ask(url, PROMPTS[task]["q1"])
            a2, t2 = ask(url, PROMPTS[task]["q2"])
            rows.append({"task": task, "setting": os.path.basename(os.path.dirname(video)),
                         "episode": os.path.basename(video), "step": step,
                         "truth_grasp": truth1, "pred_grasp": yes_no(a1), "ans1": a1,
                         "truth_above": truth2, "pred_above": yes_no(a2), "ans2": a2,
                         "dist": dist, "latency": round((t1 + t2) / 2, 2)})
        print(f"  {os.path.basename(video)[:48]} frames={len(frames)}", flush=True)

    def report(key_truth, key_pred, name):
        n = [r for r in rows if r[key_pred] is not None]
        tp = sum(1 for r in n if r[key_truth] and r[key_pred])
        tn = sum(1 for r in n if not r[key_truth] and not r[key_pred])
        fp = sum(1 for r in n if not r[key_truth] and r[key_pred])
        fn = sum(1 for r in n if r[key_truth] and not r[key_pred])
        total = len(n)
        acc = (tp + tn) / total if total else 0
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        print(f"\n{name}: n={total}  acc={acc:.3f}  precision={prec:.3f}  recall={rec:.3f}")
        print(f"  TP={tp} FP={fp} TN={tn} FN={fn}  unparsed={len(rows)-total}")

    report("truth_grasp", "pred_grasp", "Q1 夹住物体了吗")
    report("truth_above", "pred_above", "Q2 物体在目标上方了吗")
    for task in ("t1", "t2"):
        sub = [r for r in rows if r["task"] == task]
        if not sub:
            continue
        ok1 = sum(1 for r in sub if r["pred_grasp"] == r["truth_grasp"])
        ok2 = sum(1 for r in sub if r["pred_above"] == r["truth_above"])
        print(f"  {task}: Q1 acc={ok1/len(sub):.3f}  Q2 acc={ok2/len(sub):.3f}  n={len(sub)}")

    with open(os.path.join(args.root, "vlm_offline_check.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} rows")


if __name__ == "__main__":
    main()
