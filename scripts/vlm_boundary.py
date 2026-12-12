"""Calibration curve: at what true distance does the VLM switch from B to A?

Samples frames bucketed by the ground-truth xy distance and prints the answers,
so the effective decision boundary and its noise are visible.
"""
import base64
import io
import json
import os

import numpy as np
import requests
from PIL import Image

import mediapy as media

ROOT = "results/agent_formal_v2"
ROWS = os.path.join(ROOT, "vlm_offline_check.jsonl")
PROMPT = ("Which is closer to the truth: (A) the eggplant is over the yellow basket, "
          "(B) the eggplant is not over the yellow basket. Answer A or B.")
BUCKETS = [(0.00, 0.04), (0.04, 0.08), (0.08, 0.12), (0.12, 0.18), (0.18, 0.30)]


def ask(url):
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": PROMPT}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
held = [r for r in rows if r["truth_grasp"] and r["dist"] is not None]
cache = {}
for r in held:
    video = os.path.join(ROOT, r["setting"], r["episode"])
    if video not in cache:
        cache[video] = media.read_video(video)

for lo, hi in BUCKETS:
    items = [r for r in held if lo <= r["dist"] < hi][:5]
    if not items:
        print(f"[{lo:.2f},{hi:.2f}) 无样本")
        continue
    answers = []
    for r in items:
        frames = cache[os.path.join(ROOT, r["setting"], r["episode"])]
        frame = np.asarray(frames[min(r["step"] + 1, len(frames) - 1)])
        buf = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        answers.append((round(r["dist"], 3), ask(url)))
    a = sum(1 for _, ans in answers if ans.strip().upper().startswith("A"))
    print(f"[{lo:.2f},{hi:.2f}) n={len(answers)} 答A={a}  {answers}")
