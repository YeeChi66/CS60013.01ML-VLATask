"""Test prompt variants on the actual hover frames (object exactly over the basket, 12 cm up).

All frames are ground-truth positive, so a usable prompt should answer A (or Yes) on
most of them. Also includes far frames as a control.
"""
import base64
import glob
import io
import os

import imageio.v2 as imageio
import numpy as np
import requests
from PIL import Image

HOVER = "results/agent_hover_dump/frames"
FAR = "results/agent_formal_v2"  # not used directly; far control comes from the same run

PROMPTS = {
    "v0 当前用法": "Which is closer to the truth: (A) the eggplant is over the yellow basket, "
                   "(B) the eggplant is not over the yellow basket. Answer A or B.",
    "v1 忽略高度": "The gripper holds the eggplant. Ignoring how high it is, is the eggplant "
                   "horizontally above the yellow basket? Answer A (yes) or B (no).",
    "v2 指出篮子": "Find the yellow basket in the image. Is the object held by the gripper directly "
                   "above that basket? Answer A (yes) or B (no).",
    "v3 投影描述": "In the image the eggplant hangs from the gripper and should appear higher than the "
                   "basket because it is lifted. Is it above the basket? Answer A (yes) or B (no).",
    "v4 是否可落": "If the robot opened its gripper now, would the eggplant fall into the yellow basket? "
                   "Answer A (yes) or B (no).",
}


def ask(url, prompt):
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


files = sorted(glob.glob(os.path.join(HOVER, "*.png")))[:12]
print(f"hover frames (ground truth: over the basket) = {len(files)}")
urls = []
for f in files:
    img = imageio.imread(f)
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img)).convert("RGB").save(buf, format="PNG")
    urls.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())

for name, prompt in PROMPTS.items():
    answers = [ask(u, prompt) for u in urls]
    a = sum(1 for x in answers if x.strip().upper().startswith("A") or "yes" in x.lower())
    print(f"{name:12s} A/Yes {a}/{len(answers)}   {answers}")
