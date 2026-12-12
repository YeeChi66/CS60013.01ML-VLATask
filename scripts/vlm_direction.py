"""Is the VLM good at relative direction (left/right, above/below)?

A weak but consistent direction judgement can drive a closed-loop visual servo, which
is how you get precision out of a coarse model. This checks the judgement against the
true relative position of the target.
"""
import base64
import glob
import io
import json
import os
import re

import imageio.v2 as imageio
import numpy as np
import requests
from PIL import Image

import mediapy as media

HOVER = "results/agent_hover_dump/frames"
ROOT = "results/agent_formal_v2"
ROWS = os.path.join(ROOT, "vlm_offline_check.jsonl")
PROMPT = ("In the image, is the yellow basket to the LEFT or to the RIGHT of the eggplant? "
          "Answer with one word: LEFT or RIGHT.")


def ask(url):
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 6,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": PROMPT}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def encode(frame):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(frame)).convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def truth_from_logs(setting, episode, step):
    base = re.sub(r"_success_(True|False)$", "", episode.replace(".mp4", ""))
    path = os.path.join(ROOT, setting, "steps", base + ".jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    r = rows[min(step, len(rows) - 1)]
    return r.get("after_src_pos"), r.get("after_tgt_pos")


def check(name, url, src, tgt):
    ans = ask(url)
    side = "LEFT" if "left" in ans.lower() else ("RIGHT" if "right" in ans.lower() else "?")
    # world: camera looks roughly along -y, so world +x maps to image... measured separately.
    dx = tgt[0] - src[0]
    print(f"  {name:28s} vlm={side:5s} dx_true={dx:+.3f}  (raw {ans!r})")
    return side, np.sign(dx)


print("== hover frames ==")
for f in sorted(glob.glob(os.path.join(HOVER, "*.png")))[:6]:
    base = os.path.basename(f)
    parts = re.match(r"(widowx_.+?_seed_\d+)_step(\d+)\.png", base)
    setting = "S2p_v3_oracle_prim"  # hover frames come from a reach run, no matching log
    print(f"  {base} (无对应日志，仅看回答)")
    print("   ", ask(encode(imageio.imread(f))))

rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
held = [r for r in rows if r["truth_grasp"] and r["dist"] is not None]
print("== far frames (10-30 cm) ==")
cache = {}
for r in [x for x in held if 0.10 <= x["dist"] < 0.30][:8]:
    video = os.path.join(ROOT, r["setting"], r["episode"])
    if video not in cache:
        cache[video] = media.read_video(video)
    frames = cache[video]
    src, tgt = truth_from_logs(r["setting"], r["episode"], r["step"])
    if src is None or tgt is None:
        continue
    check(f"{r['episode'][22:40]}/{r['step']}", encode(frames[min(r["step"] + 1, len(frames) - 1)]), src, tgt)
