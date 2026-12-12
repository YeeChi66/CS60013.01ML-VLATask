"""Merge the v3 LoRA adapter into the Base, exactly as merge_adapter() in
scripts/finetune_openvla_bridge.py, without importing TensorFlow.

    python scripts/merge_v3.py --base models/openvla-7b \
        --adapter checkpoints/openvla_bridge_lora_v3/best_adapter \
        --out models/openvla-7b-bridge-lora-v3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("models/openvla-7b"))
    p.add_argument("--adapter", type=Path, default=Path("checkpoints/openvla_bridge_lora_v3/best_adapter"))
    p.add_argument("--out", type=Path, default=Path("models/openvla-7b-bridge-lora-v3"))
    args = p.parse_args()

    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    base = AutoModelForVision2Seq.from_pretrained(
        args.base, attn_implementation="sdpa", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    processor.save_pretrained(args.out)
    for name in ("configuration_prismatic.py", "modeling_prismatic.py", "processing_prismatic.py"):
        src, dst = args.base / name, args.out / name
        if src.exists() and not dst.exists():
            dst.write_bytes(src.read_bytes())
    print(f"merged model saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
