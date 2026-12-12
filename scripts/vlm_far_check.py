"""v1 prompt on far frames (object held but 12-30 cm from the target) - should answer B."""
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
PROMPT = ("The gripper holds the eggplant. Ignoring how high it is, is the eggplant horizontally "
          "above the yellow basket? Answer A (yes) or B (no).")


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
buckets = [(0.10, 0.16), (0.16, 0.24), (0.24, 0.35)]
cache = {}
for lo, hi in buckets:
    items = [r for r in held if lo <= r["dist"] < hi][:5]
    if not items:
        print(f"[{lo},{hi}) 无样本")
        continue
    ans = []
    for r in items:
        video = os.path.join(ROOT, r["setting"], r["episode"])
        if video not in cache:
            cache[video] = media.read_video(video)
        frames = cache[video]
        frame = np.asarray(frames[min(r["step"] + 1, len(frames) - 1)])
        buf = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        ans.append((round(r["dist"], 3), ask(url)))
    a = sum(1 for _, x in ans if x.strip().upper().startswith("A"))
    print(f"[{lo:.2f},{hi:.2f}) n={len(ans)} 答A={a}  {ans}")
