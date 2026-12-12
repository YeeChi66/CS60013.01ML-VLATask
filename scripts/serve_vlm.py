"""Serve a Qwen2.5-VL model behind a minimal OpenAI-compatible endpoint.

Only POST /v1/chat/completions with one user message (image_url + text) is
supported, which is all scripts/planner.py sends. Run it in its OWN conda env:
OpenVLA pins transformers 4.40.x, while Qwen2.5-VL needs transformers >= 4.49.

    conda create -n vlm python=3.10 -y
    conda activate vlm
    pip install "torch>=2.2" "transformers>=4.49" accelerate pillow
    python scripts/serve_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --port 8001

Instead of this script you can use vLLM (`vllm serve <model> --port 8001`) or a
hosted OpenAI-compatible API; the planner client is the same. Binds to
127.0.0.1 by default.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-pixels", type=int, default=640 * 480)
    return p.parse_args()


def decode_image(url: str) -> Image.Image:
    if not url.startswith("data:"):
        raise ValueError("only data: URLs are accepted")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def main() -> None:
    args = parse_args()
    print(f"loading {args.model}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    model.eval()
    lock = threading.Lock()

    def generate(messages: list, max_tokens: int) -> str:
        content = messages[-1]["content"]
        images, parts = [], []
        for item in content:
            if item["type"] == "image_url":
                images.append(decode_image(item["image_url"]["url"]))
                parts.append({"type": "image"})
            elif item["type"] == "text":
                parts.append({"type": "text", "text": item["text"]})
        chat = [{"role": "user", "content": parts}]
        text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images or None, return_tensors="pt").to(args.device)
        with lock, torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"status": "ok", "model": args.model})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send(404, {"error": "unsupported path"})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                answer = generate(payload["messages"], int(payload.get("max_tokens", 8)))
                self._send(200, {
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": args.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                 "finish_reason": "stop"}],
                })
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format, *args_):
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"vlm server http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
