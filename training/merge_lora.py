#!/usr/bin/env python3
"""Merge a DreamLite2 LoRA adapter into a checkpoint bundle.

Works for both checkpoints because DreamLite2-base and DreamLite2-mobile use
the identical transformer architecture/config (verified against the published
config.json files) -- only the weights (20-step CFG base vs 4-step distilled)
differ. Merging is therefore mechanical; whether a base-trained adapter keeps
its effect on the distilled student is an empirical question, so sweep
--scale (try 0.5 / 0.75 / 1.0) and compare the same prompts/seeds.

Examples:
  # Merge into base, validate at 20 steps with upstream infer.py
  python training/merge_lora.py --checkpoint ./models/DreamLite2-base \
      --adapter ./output/gen-lora/final --output ./models/DreamLite2-base-lora

  # Merge into the distilled mobile checkpoint for 4-step use
  python training/merge_lora.py --checkpoint ./models/DreamLite2-mobile \
      --adapter ./output/gen-lora/final --output ./models/DreamLite2-mobile-lora --scale 0.75
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

WEIGHT_FILE = "diffusion_pytorch_model.safetensors"


def ensure_upstream(repo: str | None) -> None:
    for cand in [repo, "./DreamLite2", "/content/DreamLite2", "./DreamLite2-upstream"]:
        if cand and (Path(cand) / "dreamlite2").is_dir():
            sys.path.insert(0, str(Path(cand).resolve()))
            return
    raise RuntimeError("Cannot find bytedance/DreamLite2 checkout; clone it and pass --dreamlite2_repo")


def apply_scale(peft_model, scale: float) -> None:
    if scale == 1.0:
        return
    n = 0
    for module in peft_model.modules():
        lora_b = getattr(module, "lora_B", None)
        if lora_b is None:
            continue
        for layer in lora_b.values():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.data.mul_(scale)
                n += 1
    print(f"Scaled {n} LoRA B matrices by {scale}")


def main():
    p = argparse.ArgumentParser(description="Merge a DreamLite2 LoRA into a checkpoint bundle")
    p.add_argument("--checkpoint", required=True, help="Bundle dir (DreamLite2-base or DreamLite2-mobile)")
    p.add_argument("--adapter", required=True, help="PEFT adapter dir from train_lora.py")
    p.add_argument("--output", required=True)
    p.add_argument("--dreamlite2_repo", default=None)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16",
                   help="Dtype of the written transformer weights (mobile reference files are bf16)")
    p.add_argument("--mode", choices=["bundle", "transformer_dir"], default="bundle",
                   help="bundle: copy whole checkpoint, replace transformer weights. "
                        "transformer_dir: save only the merged transformer (diffusers layout)")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output path")
    args = p.parse_args()
    ensure_upstream(args.dreamlite2_repo)

    from dreamlite2.pipelines.dreamlite2.pipeline_common import load_model_config, load_transformer
    from peft import PeftModel
    from safetensors.torch import save_file

    ckpt = Path(args.checkpoint).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    weight_path = ckpt / "transformer" / WEIGHT_FILE
    if not weight_path.is_file():
        weight_path = ckpt / WEIGHT_FILE
    if not weight_path.is_file():
        raise FileNotFoundError(f"No transformer weights under {ckpt} (looked for {WEIGHT_FILE})")

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    config, _ = load_model_config(weight_path.with_name("config.json"))
    transformer = load_transformer(weight_path, config, "cpu", dtype)

    peft_model = PeftModel.from_pretrained(transformer, args.adapter)
    apply_scale(peft_model, args.scale)
    merged = peft_model.merge_and_unload()
    state = {k: v.detach().to(dtype).contiguous() for k, v in merged.state_dict().items()}

    if args.mode == "bundle":
        if out.exists():
            if args.overwrite:
                shutil.rmtree(out)
            else:
                raise FileExistsError(f"Output exists: {out} (remove it, pass --overwrite, or pick another --output)")
        shutil.copytree(ckpt, out)
        target = out / "transformer" / WEIGHT_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(state, str(target), metadata={"format": "pt"})
        print(f"Merged bundle -> {out}")
        print("Validate with upstream infer.py (base) or infer_mobile.py (mobile), e.g.:")
        print(f"  python infer_mobile.py --model_id {out} --prompt \"...\" --seed 42")
    else:
        if out.exists() and args.overwrite:
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(out)
        print(f"Merged transformer -> {out} (diffusers layout)")


if __name__ == "__main__":
    main()
