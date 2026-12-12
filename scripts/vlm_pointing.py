"""Can Qwen2.5-VL point at the objects? Compare pixel distance for hover vs 10-15 cm frames."""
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

POINT_PROMPT = ("Locate the {obj} in this image. Give the centre point as (x, y), where x and y are "
                "integers between 0 and 1000 (0 is the left/top edge). Answer with the pair only.")


def ask(url, prompt):
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 24,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def parse_point(text):
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    if len(nums) < 2:
        return None
    return float(nums[0]), float(nums[1])


def encode(frame):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(frame)).convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def points(url):
    egg = ask(url, POINT_PROMPT.format(obj="eggplant"))
    bas = ask(url, POINT_PROMPT.format(obj="yellow basket"))
    return parse_point(egg), parse_point(bas), egg, bas


print("== hover frames (true offset 0) ==")
hover_d = []
for f in sorted(glob.glob(os.path.join(HOVER, "*.png")))[:8]:
    e, b, raw_e, raw_b = points(encode(imageio.imread(f)))
    if e and b:
        d = ((e[0] - b[0]) ** 2 + (e[1] - b[1]) ** 2) ** 0.5
        hover_d.append(d)
        print(f"  {os.path.basename(f)[-20:]} egg={e} basket={b} pixdist={d:.0f}")
    else:
        print(f"  {os.path.basename(f)[-20:]} parse fail: {raw_e!r} / {raw_b!r}")

rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
held = [r for r in rows if r["truth_grasp"] and r["dist"] is not None]
print("== 10-15 cm frames ==")
far_d = []
cache = {}
for r in [x for x in held if 0.10 <= x["dist"] < 0.16][:6]:
    video = os.path.join(ROOT, r["setting"], r["episode"])
    if video not in cache:
        cache[video] = media.read_video(video)
    frames = cache[video]
    e, b, raw_e, raw_b = points(encode(frames[min(r["step"] + 1, len(frames) - 1)]))
    if e and b:
        d = ((e[0] - b[0]) ** 2 + (e[1] - b[1]) ** 2) ** 0.5
        far_d.append(d)
        print(f"  true={r['dist']:.3f} egg={e} basket={b} pixdist={d:.0f}")
    else:
        print(f"  true={r['dist']:.3f} parse fail: {raw_e!r} / {raw_b!r}")

if hover_d and far_d:
    print(f"\nhover  mean pixdist={np.mean(hover_d):.0f}  far mean pixdist={np.mean(far_d):.0f}")
