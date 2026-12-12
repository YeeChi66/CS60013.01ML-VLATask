"""Find a prompt with both high recall at the target and low false-positive at 10-25 cm."""
import base64
import glob
import io
import json
import os

import imageio.v2 as imageio
import numpy as np
import requests
from PIL import Image

import mediapy as media

HOVER = "results/agent_hover_dump/frames"
ROOT = "results/agent_formal_v2"
ROWS = os.path.join(ROOT, "vlm_offline_check.jsonl")

PROMPTS = {
    "p1 中心对齐": "Is the eggplant directly above the centre of the yellow basket? "
                   "Answer A (directly above) or B (offset to one side).",
    "p2 对齐与否": "Compare the horizontal position of the eggplant with the yellow basket. "
                   "Are they aligned? Answer A (aligned) or B (misaligned).",
    "p3 几厘米内": "Is the eggplant within a few centimetres of being directly above the yellow basket? "
                   "Answer A (yes) or B (no).",
    "p4 落下即中": "Is the eggplant positioned so that opening the gripper now would drop it into the "
                   "yellow basket? Answer A (yes) or B (no).",
}


def ask(url, prompt):
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def encode(frame):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(frame)).convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


pos_urls = [encode(imageio.imread(f)) for f in sorted(glob.glob(os.path.join(HOVER, "*.png")))[:12]]

rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
held = [r for r in rows if r["truth_grasp"] and r["dist"] is not None]
neg_urls = []
cache = {}
for r in [x for x in held if 0.10 <= x["dist"] < 0.16][:5] + [x for x in held if 0.16 <= x["dist"] < 0.30][:5]:
    video = os.path.join(ROOT, r["setting"], r["episode"])
    if video not in cache:
        cache[video] = media.read_video(video)
    frames = cache[video]
    neg_urls.append((r["dist"], encode(frames[min(r["step"] + 1, len(frames) - 1)])))

for name, prompt in PROMPTS.items():
    pa = [ask(u, prompt) for u in pos_urls]
    na = [(round(d, 3), ask(u, prompt)) for d, u in neg_urls]
    yes = lambda x: x.strip().upper().startswith("A")
    print(f"{name:10s} 正样本 {sum(map(yes, pa))}/{len(pa)}   负样本 {sum(1 for _, x in na if yes(x))}/{len(na)}")
    print(f"           负样本明细 {na}")
