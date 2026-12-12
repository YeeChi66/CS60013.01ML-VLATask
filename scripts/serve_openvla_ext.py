"""scripts/serve_openvla.py with a selectable inference precision.

Same request/response format and prompt as the B-class server. The only
addition is --dtype: bf16 (B-class default) or fp32. Weights are not changed;
fp32 only changes the numerics of the forward pass.
"""

from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

UNNORM_KEY = "bridge_orig"
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dtype = DTYPES[args.dtype]
    print(f"loading {args.model} dtype={args.dtype}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model, attn_implementation="sdpa", torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(args.device)
    model.eval()
    lock = threading.Lock()

    stats = model.get_action_stats(UNNORM_KEY)
    mask = np.asarray(stats.get("mask", np.ones_like(stats["q01"], dtype=bool)))
    high, low = np.asarray(stats["q99"]), np.asarray(stats["q01"])
    centers = np.asarray(model.bin_centers)
    bin_token_ids = torch.as_tensor(model.vocab_size - 1 - np.arange(len(centers)), device=args.device)
    close_bins = torch.as_tensor(centers < 0.5, device=args.device)

    def predict(image: np.ndarray, instruction: str) -> tuple[list[float], float]:
        """Same tokens as model.predict_action (greedy); also returns P(close) of the gripper token.

        P(close) is the softmax mass of gripper bins whose centre is < 0.5, renormalised over the
        action bins. The action itself is the argmax decode, exactly as in predict_action.
        """
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        inputs = processor(prompt, Image.fromarray(image).convert("RGB")).to(args.device, dtype=dtype)
        input_ids = inputs.pop("input_ids")
        if not torch.all(input_ids[:, -1] == 29871):  # as in predict_action
            input_ids = torch.cat((input_ids, torch.tensor([[29871]], device=input_ids.device)), dim=1)
        with lock, torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=7, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, **inputs)
        tokens = out.sequences[0, -7:].cpu().numpy()
        disc = np.clip(model.vocab_size - tokens - 1, 0, len(centers) - 1)
        norm = centers[disc]
        action = np.where(mask, 0.5 * (norm + 1) * (high - low) + low, norm)
        probs = torch.softmax(out.scores[-1][0].float(), dim=-1)[bin_token_ids]
        p_close = float((probs * close_bins).sum() / probs.sum())
        return np.asarray(action, dtype=np.float64).reshape(-1).tolist(), p_close

    # Self-check: the custom decode must reproduce predict_action on a random image.
    rng = np.random.default_rng(0)
    probe_img = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    ref_inputs = processor("In: What action should the robot take to put the spoon on the towel?\nOut:",
                           Image.fromarray(probe_img)).to(args.device, dtype=dtype)
    with torch.inference_mode():
        ref = np.asarray(model.predict_action(**ref_inputs, unnorm_key=UNNORM_KEY, do_sample=False)).reshape(-1)
    mine, pc = predict(probe_img, "put the spoon on the towel")
    if not np.allclose(ref, mine, atol=1e-6):
        raise SystemExit(f"custom decode differs from predict_action: {ref} vs {mine}")
    print(f"self-check ok, p_close={pc:.3f}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"status": "ok", "dtype": args.dtype})

        def do_POST(self):
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                image = np.frombuffer(base64.b64decode(payload["image"]), dtype=np.uint8).reshape(payload["shape"])
                action, p_close = predict(image, payload["instruction"])
                self._send(200, {"action": action, "p_close": p_close})
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def log_message(self, format, *args_):
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"openvla server http://{args.host}:{args.port} dtype={args.dtype}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
