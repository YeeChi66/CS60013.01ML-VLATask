"""Prompt variants for the single question that matters: is the object over the target?

Takes frames already logged in vlm_offline_check.jsonl, splits them into
"held and within the target zone" (positive) and "held but still far" (negative),
and reports the yes-rate of each prompt on both sets. A usable release trigger
needs a high yes-rate on positives and a low one on negatives.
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

PROMPT_VARIANTS = {
    "v1 方位+目的": "Is the eggplant directly above the basket, ready to be put in? Answer Yes or No.",
    "v2 纯方位": "Look at the eggplant and the yellow basket. Is the eggplant horizontally over the basket? Answer Yes or No.",
    "v3 二选一": ("Which is closer to the truth: (A) the eggplant is over the basket, "
                  "(B) the eggplant is not over the basket. Answer A or B."),
    "v4 要不要松手": ("The robot is holding the eggplant. Should it open the gripper now so the "
                      "eggplant falls into the yellow basket? Answer Yes or No."),
}


def ask(url: str, prompt: str) -> str:
    body = {"model": "Qwen2.5-VL-7B-Instruct", "temperature": 0, "max_tokens": 4,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt}]}]}
    r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def hit(answer: str, ab_format: bool) -> bool:
    low = answer.lower()
    if ab_format:
        return low.strip().startswith("a")
    return "yes" in low


def main() -> None:
    rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
    pos, neg = [], []
    for r in rows:
        if not r["truth_grasp"] or r["dist"] is None:
            continue
        if r["dist"] < 0.10:
            pos.append(r)
        elif 0.10 <= r["dist"] < 0.25:
            neg.append(r)
    pos, neg = pos[:14], neg[:14]
    print(f"positives={len(pos)} negatives={len(neg)}", flush=True)

    cache, urls = {}, {}
    for r in pos + neg:
        video = os.path.join(ROOT, r["setting"], r["episode"])
        if video not in cache:
            cache[video] = media.read_video(video)
        frame = np.asarray(cache[video][min(r["step"] + 1, len(cache[video]) - 1)])
        buf = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buf, format="PNG")
        urls[(r["episode"], r["step"])] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    for name, prompt in PROMPT_VARIANTS.items():
        ab = name.startswith("v3")
        yes_pos = sum(hit(ask(urls[(r["episode"], r["step"])], prompt), ab) for r in pos)
        yes_neg = sum(hit(ask(urls[(r["episode"], r["step"])], prompt), ab) for r in neg)
        print(f"{name:12s} 正样本 yes={yes_pos}/{len(pos)}  负样本 yes={yes_neg}/{len(neg)}", flush=True)


if __name__ == "__main__":
    main()
