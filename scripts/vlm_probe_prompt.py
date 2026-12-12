"""Ask the exact in-run prompt on frames where the object is at the target (dist ~0).

Prints the raw answers so a parsing or wording problem is visible.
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


def ask(url):
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": PROMPT}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
near = [r for r in rows if r["dist"] is not None and r["dist"] < 0.04][:10]
far = [r for r in rows if r["dist"] is not None and 0.15 < r["dist"] < 0.30][:6]
print(f"near-target frames={len(near)}  far frames={len(far)}")

cache = {}
for r in near + far:
    video = os.path.join(ROOT, r["setting"], r["episode"])
    if video not in cache:
        cache[video] = media.read_video(video)

for label, items in (("NEAR (dist<0.04, 应为 A)", near), ("FAR (0.15-0.30, 应为 B)", far)):
    print("==", label)
    for r in items:
        frames = cache[os.path.join(ROOT, r["setting"], r["episode"])]
        frame = np.asarray(frames[min(r["step"] + 1, len(frames) - 1)])
        buf = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        print(f"  dist={r['dist']:.3f} step={r['step']:2d} -> {ask(url)!r}")
