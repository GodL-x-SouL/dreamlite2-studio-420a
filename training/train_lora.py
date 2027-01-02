#!/usr/bin/env python3
"""Train a LoRA adapter for DreamLite2 (base checkpoint).

Adapted from ByteDance's DreamLite v1 LoRA scripts to the DreamLite2 DiT:
the U-Net is replaced by DreamLite2Transformer2DModel, conditioning uses the
public pipeline's Qwen3.5 text encoder and TAEF2 VAE helpers, and the loss is
flow-matching velocity MSE (target = noise - latent), matching the public
FlowMatchEulerDiscreteScheduler sampling in pipeline_common.py.

Colab T4 notes (16GB VRAM):
  * Frozen VAE/text-encoder outputs are precomputed once and cached, then the
    encoders are unloaded. Training only holds the transformer on the GPU.
  * fp16 is auto-selected on pre-Ampere GPUs (T4 has no bf16 tensor cores);
    pass --dtype bf16 on Ampere/Hopper GPUs.
  * Gradient checkpointing is on by default; use --batch_size 1 with
    --grad_accum 4-8 at 1024px.

Example (generate mode):
  python training/train_lora.py \
      --model_dir ./models/DreamLite2-base \
      --dreamlite2_repo ./DreamLite2 \
      --mode generate --data_dir ./dataset-gen \
      --output_dir ./output/gen-lora --max_steps 2000 --save_every 250
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageFilter

WEIGHT_FILE = "diffusion_pytorch_model.safetensors"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def ensure_upstream(repo: str | None) -> None:
    """Make the public bytedance/DreamLite2 checkout importable as `dreamlite2`."""
    candidates = [repo, "./DreamLite2", "/content/DreamLite2", "./DreamLite2-upstream"]
    for cand in candidates:
        if cand and (Path(cand) / "dreamlite2").is_dir():
            sys.path.insert(0, str(Path(cand).resolve()))
            return
    raise RuntimeError(
        "Cannot find the bytedance/DreamLite2 checkout (a directory containing dreamlite2/). "
        "Clone it: git clone https://github.com/bytedance/DreamLite2 DreamLite2 "
        "and pass --dreamlite2_repo ./DreamLite2"
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    prompt: str
    target: Path
    source: Path | None = None  # edit mode only


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_samples(data_dir: Path, mode: str, default_prompt: str | None) -> list[Sample]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset dir not found: {data_dir}")

    meta_path = next(
        (data_dir / n for n in ("metadata.jsonl", "captions.jsonl", "pairs.jsonl")
         if (data_dir / n).is_file()),
        None,
    )
    samples: list[Sample] = []
    if meta_path is not None:
        for row in _read_jsonl(meta_path):
            text = row.get("text") or row.get("caption") or row.get("prompt") or default_prompt
            if not text:
                raise ValueError(f"No text/prompt in {meta_path} row: {row}")
            if mode == "generate":
                f = row.get("file") or row.get("image") or row.get("target")
                if not f:
                    raise ValueError(f"Generate row needs file/image/target: {row}")
                samples.append(Sample(text, data_dir / f))
            else:
                src, tgt = row.get("source"), row.get("target")
                if not src or not tgt:
                    raise ValueError(f"Edit row needs source and target: {row}")
                samples.append(Sample(text, data_dir / tgt, data_dir / src))
    else:
        if mode != "generate":
            raise FileNotFoundError(
                f"{data_dir} has no metadata.jsonl/captions.jsonl/pairs.jsonl; "
                "edit mode needs one row per pair: {\"source\": ..., \"target\": ..., \"text\": ...}"
            )
        for img in sorted(p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            txt = img.with_suffix(".txt")
            text = txt.read_text(encoding="utf-8").strip() if txt.is_file() else default_prompt
            if not text:
                raise ValueError(f"No caption for {img.name}: add {img.with_suffix('.txt').name} or --default_prompt")
            samples.append(Sample(text, img))

    missing = [s for s in samples if not s.target.is_file() or (s.source and not s.source.is_file())]
    if missing:
        raise FileNotFoundError(f"Dataset files missing, e.g. {missing[0]}")
    if not samples:
        raise ValueError(f"No samples found in {data_dir}")
    return samples


def load_image_square(path: Path, resolution: int, fit: str = "pad") -> Image.Image:
    img = Image.open(path).convert("RGB")
    if fit == "stretch":
        return img.resize((resolution, resolution), Image.Resampling.LANCZOS)
    w, h = img.size
    if fit == "crop":
        scale = max(resolution / w, resolution / h)
        if scale != 1.0:
            img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        w, h = img.size
        left, top = (w - resolution) // 2, (h - resolution) // 2
        return img.crop((left, top, left + resolution, top + resolution))
    if fit != "pad":
        raise ValueError(f"Unsupported image fit {fit!r}; use pad, crop or stretch")
    # Preserve the whole image (hands, wrists, feet) and fill the square with a
    # blurred cover of the same frame instead of cropping content away.
    scale = min(resolution / w, resolution / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    foreground = img.resize((new_w, new_h), Image.Resampling.LANCZOS) if (new_w, new_h) != (w, h) else img.copy()
    cover_scale = max(resolution / w, resolution / h)
    cover_w, cover_h = max(resolution, round(w * cover_scale)), max(resolution, round(h * cover_scale))
    background = img.resize((cover_w, cover_h), Image.Resampling.LANCZOS)
    left, top = (cover_w - resolution) // 2, (cover_h - resolution) // 2
    background = background.crop((left, top, left + resolution, top + resolution))
    background = background.filter(ImageFilter.GaussianBlur(radius=max(8, resolution // 32)))
    background.paste(foreground, ((resolution - new_w) // 2, (resolution - new_h) // 2))
    return background


# --------------------------------------------------------------------------- #
# Checkpoint resolution (mirrors DreamLite2Pipeline bundle layout)
# --------------------------------------------------------------------------- #
def resolve_paths(args) -> dict[str, Path]:
    model_dir = Path(args.model_dir).expanduser() if args.model_dir else None
    transformer = Path(args.transformer_path).expanduser() if args.transformer_path else None
    qwen = Path(args.qwen_path).expanduser() if args.qwen_path else None
    taef2 = Path(args.taef2_path).expanduser() if args.taef2_path else None
    tokenizer = Path(args.tokenizer_path).expanduser() if args.tokenizer_path else None

    if transformer is None and model_dir is not None:
        if (model_dir / "transformer" / WEIGHT_FILE).is_file():
            transformer = model_dir / "transformer" / WEIGHT_FILE
            qwen = qwen or model_dir / "text_encoder"
            tokenizer = tokenizer or model_dir / "tokenizer"
            taef2 = taef2 or model_dir / "vae" / WEIGHT_FILE
        elif (model_dir / WEIGHT_FILE).is_file():
            transformer = model_dir / WEIGHT_FILE
    if transformer is None or not transformer.is_file():
        raise FileNotFoundError(
            "Transformer weights not found. Download a checkpoint bundle first, e.g.:\n"
            '  hf download ByteDance/DreamLite2 --include "DreamLite2-base/*" --local-dir models\n'
            "then pass --model_dir ./models/DreamLite2-base"
        )
    if qwen is None or taef2 is None:
        raise FileNotFoundError(
            "Need the Qwen3.5 text encoder and TAEF2 VAE paths too. "
            "Pass --model_dir (bundle) or --qwen_path/--taef2_path explicitly."
        )
    return {"transformer": transformer, "qwen": qwen, "taef2": taef2, "tokenizer": tokenizer}


def pick_dtype(args) -> torch.dtype:
    if args.dtype != "auto":
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        print("Pre-Ampere GPU (e.g. T4): using fp16 (no bf16 tensor cores).")
        return torch.float16
    return torch.bfloat16


# --------------------------------------------------------------------------- #
# LoRA target selection
# --------------------------------------------------------------------------- #
def collect_target_modules(transformer: torch.nn.Module, preset: str) -> list[str]:
    targets = []
    for name, module in transformer.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        in_block = "transformer_blocks" in name or "full_attention_blocks" in name
        if preset == "all_linear":
            if name.startswith(("dl2_time_mlp", "caption_projection", "time_embed", "dl2_patch_embed")):
                continue
            targets.append(name)
        elif in_block:
            if name.endswith(("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn2.to_q", "attn2.to_k",
                              "attn2.to_v", "attn1.to_out.0", "attn2.to_out.0")):
                targets.append(name)
            elif preset == "attn_ffn" and name.endswith((".ff.fc1", ".ff.fc2")):
                targets.append(name)
    if not targets:
        raise RuntimeError(f"No Linear modules matched preset {preset!r}")
    return targets


def sample_sigmas(batch: int, seq_len: int, device: str, sampling: str) -> torch.Tensor:
    if sampling == "uniform":
        sigma = torch.rand(batch, device=device)
    else:  # logit_normal, mu-shifted like inference scheduling
        from dreamlite2.pipelines.dreamlite2.pipeline_common import calculate_time_shift_mu

        mu = calculate_time_shift_mu(seq_len)
        sigma = torch.sigmoid(torch.randn(batch, device=device) + mu)
    return sigma.clamp_(0.001, 0.999)


# --------------------------------------------------------------------------- #
# Precompute VAE latents + prompt embeddings (frees encoder VRAM afterwards)
# --------------------------------------------------------------------------- #
def build_cache(samples, mode, res, device, dtype, paths, args) -> list[dict]:
    from dreamlite2.models import load_taef2
    from dreamlite2.pipelines.dreamlite2.pipeline_common import (
        encode_edit_prompts, encode_prompts, encode_reference_images, load_qwen,
    )

    tokenizer, text_encoder = load_qwen(str(paths["qwen"]), "cpu", dtype,
                                        tokenizer_path=paths["tokenizer"])
    text_encoder = text_encoder.to(device)
    vae = load_taef2(str(paths["taef2"]), scaling_factor=1.137, shift_factor=0.0).to(device=device, dtype=dtype)
    vae.requires_grad_(False).eval()

    encode = encode_edit_prompts if mode == "edit" else encode_prompts
    cache = []
    with torch.no_grad():
        empty_embeds, empty_mask = encode([""], tokenizer, text_encoder, device, dtype)
        for i, s in enumerate(samples):
            target = load_image_square(s.target, res, getattr(args, "image_fit", "pad"))
            lat = encode_reference_images([target], vae, height=res, width=res, device=device, dtype=dtype)[0]
            refs = []
            if mode == "edit":
                assert s.source is not None
                src = load_image_square(s.source, res, getattr(args, "image_fit", "pad"))
                refs = encode_reference_images([src], vae, height=res, width=res, device=device, dtype=dtype)
            embeds, mask = encode([s.prompt], tokenizer, text_encoder, device, dtype)
            cache.append({
                "target_latent": lat.float().cpu(),
                "ref_latents": [r.float().cpu() for r in refs],
                "prompt_embeds": embeds[0].float().cpu(),
                "prompt_mask": mask[0].float().cpu(),
                "empty_prompt_embeds": empty_embeds[0].float().cpu(),
                "empty_prompt_mask": empty_mask[0].float().cpu(),
            })
            if (i + 1) % 20 == 0 or i + 1 == len(samples):
                print(f"precomputed {i + 1}/{len(samples)}")
    del text_encoder, vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache


def dataset_fingerprint(samples: list[Sample], mode: str) -> str:
    digest = hashlib.sha256()
    digest.update(mode.encode("utf-8"))
    for sample in samples:
        digest.update(str(sample.prompt).encode("utf-8"))
        for path in (sample.target, sample.source):
            if path is None:
                continue
            stat = path.stat()
            digest.update(str(path.resolve()).encode("utf-8"))
            digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def load_or_build_cache(samples, mode, res, device, dtype, paths, args):
    if not args.cache_dir:
        return build_cache(samples, mode, res, device, dtype, paths, args)
    cache_file = Path(args.cache_dir) / f"cache-{mode}-{res}px.pt"
    fingerprint = dataset_fingerprint(samples, mode)
    fit = getattr(args, "image_fit", "pad")
    if cache_file.is_file() and not args.rebuild_cache:
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        if (
            blob.get("mode") == mode
            and blob.get("resolution") == res
            and blob.get("fit") == fit
            and blob.get("fingerprint") == fingerprint
            and len(blob["samples"]) == len(samples)
        ):
            print(f"Loaded cache {cache_file} ({len(samples)} samples)")
            return blob["samples"]
        print("Cache mismatch (dataset/resolution/fit); rebuilding")
    cache = build_cache(samples, mode, res, device, dtype, paths, args)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "mode": mode,
        "resolution": res,
        "fit": fit,
        "fingerprint": fingerprint,
        "samples": cache,
    }, cache_file)
    print(f"Saved cache {cache_file}")
    return cache


def parse_sample_prompts(args) -> list[str]:
    prompts: list[str] = []
    if args.sample_prompts_file:
        p = Path(args.sample_prompts_file).expanduser()
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    prompts.append(line)
        else:
            print(f"WARNING: sample prompts file not found: {p}")
    if not prompts and args.sample_prompts:
        for line in str(args.sample_prompts).replace(";", "\n").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)
    if not prompts:
        dataset_dir = Path(getattr(args, "data_dir", "")).expanduser()
        for name in ("sampler_prompts.txt", "sample_prompts.txt"):
            candidate = dataset_dir / name
            if candidate.is_file():
                for line in candidate.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        prompts.append(line)
                if prompts:
                    print(f"Using dataset preview prompts: {candidate}")
                    break
        if not prompts:
            candidate = dataset_dir / "sampler_prompts.json"
            if candidate.is_file():
                try:
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                    for item in payload if isinstance(payload, list) else []:
                        text = item.get("prompt") if isinstance(item, dict) else item
                        if isinstance(text, str) and text.strip():
                            prompts.append(text.strip())
                except Exception as e:
                    print(f"WARNING: could not read {candidate}: {e}")
                if prompts:
                    print(f"Using dataset preview prompts: {candidate}")
    return prompts


def prepare_sample_conditioning(args, paths, device, dtype):
    """Encode validation prompts once while the text encoder is loaded."""
    prompts = parse_sample_prompts(args)
    if not prompts:
        return []
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    cache_file = None
    if cache_dir is not None:
        key = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()[:16]
        cache_file = cache_dir / f"sample-embeds-{key}.pt"
        if cache_file.is_file():
            try:
                blob = torch.load(cache_file, map_location="cpu", weights_only=True)
                if blob.get("prompts") == prompts:
                    print(f"Loaded sample prompt embeddings: {cache_file}")
                    return blob["items"]
            except Exception as e:
                print(f"Could not load sample cache ({e}); rebuilding")
    from dreamlite2.pipelines.dreamlite2.pipeline_common import encode_prompts, load_qwen

    tokenizer, text_encoder = load_qwen(
        str(paths["qwen"]), "cpu", dtype, tokenizer_path=paths.get("tokenizer")
    )
    text_encoder = text_encoder.to(device)
    with torch.no_grad():
        empty_e, empty_m = encode_prompts([""], tokenizer, text_encoder, device, dtype)
        embeds, masks = encode_prompts(prompts, tokenizer, text_encoder, device, dtype)
    items = []
    for i, prompt in enumerate(prompts):
        items.append({
            "prompt": prompt,
            "embeds": embeds[i].float().cpu(),
            "mask": masks[i].float().cpu(),
            "empty_embeds": empty_e[0].float().cpu(),
            "empty_mask": empty_m[0].float().cpu(),
        })
    del text_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompts": prompts, "items": items}, cache_file)
        print(f"Saved sample prompt embeddings: {cache_file}")
    print(f"Prepared {len(items)} training preview prompt(s)")
    return items


class _AttrConfig(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _SampleTransformer:
    """Expose the live PEFT model with the base transformer config for sampling."""

    def __init__(self, model, config):
        self.model = model
        self.config = config if hasattr(config, "in_channels") else _AttrConfig(config)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def generate_training_samples(model, config, paths, sample_items, args, device, dtype, step):
    if not sample_items:
        return
    from dreamlite2.models import load_taef2
    from dreamlite2.pipelines.dreamlite2.pipeline_common import build_scheduler, sample

    sample_root = Path(args.sample_dir).expanduser() if args.sample_dir else Path(args.output_dir) / "samples"
    dest = sample_root / f"step-{step:06d}"
    dest.mkdir(parents=True, exist_ok=True)
    try:
        vae = load_taef2(str(paths["taef2"]), scaling_factor=1.137, shift_factor=0.0).to(device=device, dtype=dtype)
        vae.requires_grad_(False).eval()
        scheduler = build_scheduler()
        wrapper = _SampleTransformer(model, config)
        was_training = model.training
        model.eval()
        t0 = time.time()
        with torch.no_grad():
            for j, item in enumerate(sample_items):
                embeds = item["embeds"].unsqueeze(0).to(device=device, dtype=dtype)
                mask = item["mask"].unsqueeze(0).to(device=device)
                empty_e = item["empty_embeds"].unsqueeze(0).to(device=device, dtype=dtype)
                empty_m = item["empty_mask"].unsqueeze(0).to(device=device)
                images = sample(
                    wrapper, vae, scheduler, embeds, mask,
                    None if args.sample_cfg_free else empty_e,
                    None if args.sample_cfg_free else empty_m,
                    height=args.resolution,
                    width=args.resolution,
                    num_steps=args.sample_steps,
                    guidance_scale=1.0 if args.sample_cfg_free else args.sample_guidance,
                    seed=args.sample_seed + j,
                    device=device,
                    dtype=dtype,
                    vae_scale_factor=8,
                )
                images[0].save(dest / f"sample_{j + 1:02d}.png")
        manifest = {
            "step": step,
            "prompts": [it["prompt"] for it in sample_items],
            "files": [f"sample_{j + 1:02d}.png" for j in range(len(sample_items))],
            "seed": args.sample_seed,
            "steps": args.sample_steps,
            "guidance": 1.0 if args.sample_cfg_free else args.sample_guidance,
            "cfg_free": bool(args.sample_cfg_free),
            "seconds": round(time.time() - t0, 2),
        }
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (sample_root / "latest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"sample step {step}: {len(sample_items)} image(s) -> {dest} ({manifest['seconds']}s)", flush=True)
        model.train(was_training)
        del vae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"WARNING: training preview sampling failed at step {step}: {type(e).__name__}: {e}", flush=True)
        try:
            model.train()
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def collate(items: list[dict], device: str, dtype: torch.dtype, mode: str):
    latents = torch.stack([it["target_latent"] for it in items]).to(device=device, dtype=dtype)
    maxlen = max(it["prompt_embeds"].shape[0] for it in items)
    embeds = latents.new_zeros((len(items), maxlen, items[0]["prompt_embeds"].shape[1]), dtype=dtype)
    mask = torch.zeros((len(items), maxlen), dtype=torch.long, device=device)
    empty_embeds = latents.new_zeros(embeds.shape, dtype=dtype)
    empty_mask = torch.zeros((len(items), maxlen), dtype=torch.long, device=device)
    for i, it in enumerate(items):
        n = it["prompt_embeds"].shape[0]
        embeds[i, :n] = it["prompt_embeds"].to(device=device, dtype=dtype)
        mask[i, :n] = it["prompt_mask"].to(device=device, dtype=torch.long)
        if "empty_prompt_embeds" in it:
            en = it["empty_prompt_embeds"].shape[0]
            empty_embeds[i, :en] = it["empty_prompt_embeds"].to(device=device, dtype=dtype)
            empty_mask[i, :en] = it["empty_prompt_mask"].to(device=device, dtype=torch.long)
    ref_pack = None
    if mode == "edit":
        b = len(items)
        ref_pack = {
            "latents": [it["ref_latents"][0].to(device=device, dtype=dtype) for it in items],
            "batch_idx": torch.arange(b, device=device),
            "slot_idx": torch.zeros(b, dtype=torch.long, device=device),
            "batch_size": b,
            "num_ref": 1,
        }
    return latents, embeds, mask, empty_embeds, empty_mask, ref_pack


def enable_gradient_checkpointing(model, base_model) -> bool:
    """Enable checkpointing across diffusers API renames (0.44 dropped the old name)."""
    import functools

    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    for obj in (model, base_model):
        fn = getattr(obj, "enable_gradient_checkpointing", None)
        if fn is not None:
            try:
                fn(gradient_checkpointing_func=ckpt_fn)
                return True
            except TypeError:
                try:
                    fn()
                    return True
                except Exception:
                    pass
        fn_old = getattr(obj, "gradient_checkpointing_enable", None)
        if fn_old is not None:
            try:
                fn_old(gradient_checkpointing_kwargs={"use_reentrant": False})
                return True
            except Exception:
                pass
    return False


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Train a LoRA for DreamLite2")
    p.add_argument("--model_dir", default="./models/DreamLite2-base",
                   help="Checkpoint bundle dir (transformer/ text_encoder/ tokenizer/ vae/)")
    p.add_argument("--transformer_path", default=None)
    p.add_argument("--qwen_path", default=None)
    p.add_argument("--taef2_path", default=None)
    p.add_argument("--tokenizer_path", default=None)
    p.add_argument("--dreamlite2_repo", default=None, help="bytedance/DreamLite2 checkout")
    p.add_argument("--mode", choices=["generate", "edit"], default="generate")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--default_prompt", default=None, help="Fallback caption when a .txt sidecar is missing")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--image_fit", choices=["pad", "crop", "stretch"], default="pad",
                   help="Fit non-square training images to the square canvas: pad preserves full hands/body, crop is the legacy center crop")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default: rank)")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--target_preset", choices=["attn", "attn_ffn", "all_linear"], default="attn_ffn")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=1, help="1 fits a T4 at 1024px")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sigma_sampling", choices=["logit_normal", "uniform"], default="logit_normal")
    p.add_argument("--cfg_dropout", type=float, default=0.1,
                   help="Caption dropout to the empty-prompt embedding (CFG dropout; use 0.0 for CFG-free mobile training)")
    p.add_argument("--cache_dir", default=None, help="Persist precomputed latents/prompt embeds here")
    p.add_argument("--rebuild_cache", action="store_true")
    p.add_argument("--resume_adapter", default=None, help="Adapter dir to continue training from")
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--sample_every", type=int, default=0, help="Generate preview samples every N optimizer steps (0 disables)")
    p.add_argument("--sample_prompts_file", default=None, help="Text file with one preview prompt per line")
    p.add_argument("--sample_prompts", default="", help="Fallback semicolon/newline separated preview prompts")
    p.add_argument("--sample_dir", default=None, help="Directory for preview samples (default: output_dir/samples)")
    p.add_argument("--sample_steps", type=int, default=20)
    p.add_argument("--sample_guidance", type=float, default=7.5)
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--sample_cfg_free", action="store_true", help="Use CFG-free sampling (mobile checkpoints)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.resolution % 32 != 0:
        raise ValueError("--resolution must be a multiple of 32")
    ensure_upstream(args.dreamlite2_repo)

    from dreamlite2.pipelines.dreamlite2.pipeline_common import load_model_config, load_transformer
    from peft import LoraConfig, PeftModel, get_peft_model

    dtype = pick_dtype(args)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; training on CPU will be extremely slow")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed); torch.manual_seed(args.seed)

    paths = resolve_paths(args)
    samples = load_samples(Path(args.data_dir), args.mode, args.default_prompt)
    print(f"Dataset: {len(samples)} samples, mode={args.mode}, res={args.resolution}, dtype={dtype}, device={device}")

    cache = load_or_build_cache(samples, args.mode, args.resolution, device, dtype, paths, args)
    sample_items = prepare_sample_conditioning(args, paths, device, dtype) if args.sample_every > 0 else []

    config, _ignored = load_model_config(paths["transformer"].with_name("config.json"))
    transformer = load_transformer(paths["transformer"], config, device, dtype)
    timestep_scale = float(config.get("timestep_scale", 1.0) or 1.0)

    if args.resume_adapter:
        model = PeftModel.from_pretrained(transformer, args.resume_adapter, is_trainable=True)
    else:
        targets = collect_target_modules(transformer, args.target_preset)
        print(f"LoRA targets ({len(targets)}): {targets[:6]}{' ...' if len(targets) > 6 else ''}")
        lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha or args.rank,
                              lora_dropout=args.dropout, bias="none", target_modules=targets)
        model = get_peft_model(transformer, lora_cfg)
    model.print_trainable_parameters()
    model.train()
    if not args.no_gradient_checkpointing:
        if not enable_gradient_checkpointing(model, transformer):
            print("WARNING: could not enable gradient checkpointing on this diffusers version; "
                  "1024px training may OOM on a T4. Pass a newer diffusers or reduce resolution.")
        try:
            model.enable_input_require_grads()
        except Exception:
            pass  # PEFT builds vary; LoRA-in-block params still receive gradients

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    micro_per_epoch = math.ceil(len(cache) / args.batch_size)
    steps_per_epoch = max(1, micro_per_epoch // args.grad_accum)
    total_micro = args.max_steps * args.grad_accum
    print(f"Micro-batches/epoch={micro_per_epoch}, optimizer steps/epoch~{steps_per_epoch}, target steps={args.max_steps}")

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    metrics_path = out / "metrics.jsonl"
    metrics_file = metrics_path.open("a", encoding="utf-8")

    patchified = 16  # VAE 8x * 2x patchification, as in inference scheduling
    seq_len = (args.resolution // patchified) ** 2

    def save_adapter(name: str):
        dest = out / name
        model.save_pretrained(dest)
        print(f"saved adapter -> {dest}")

    order = list(range(len(cache)))
    random.shuffle(order)
    cursor = 0
    micro = 0
    opt_step = 0
    running, running_n = 0.0, 0
    t0 = time.time()
    last_sample_step = 0
    base_config = None
    try:
        base_config = model.get_base_model().config
    except Exception:
        try:
            base_config = model.base_model.model.config
        except Exception:
            base_config = transformer.config
    optimizer.zero_grad(set_to_none=True)

    while opt_step < args.max_steps:
        if cursor >= len(order):
            random.shuffle(order); cursor = 0
        idx = order[cursor:cursor + args.batch_size]; cursor += len(idx)
        latents, embeds, mask, empty_embeds, empty_mask, ref_pack = collate([cache[i] for i in idx], device, dtype, args.mode)
        if args.cfg_dropout > 0:
            drop = torch.rand(latents.shape[0], device=device) < args.cfg_dropout
            if drop.any():
                embeds[drop] = empty_embeds[drop]
                mask[drop] = empty_mask[drop]

        noise = torch.randn_like(latents.float())
        sigma = sample_sigmas(latents.shape[0], seq_len, device, args.sigma_sampling).view(-1, 1, 1, 1)
        noisy = ((1 - sigma) * latents.float() + sigma * noise).to(dtype)
        target = noise - latents.float()

        pred = model(
            hidden_states=noisy,
            encoder_hidden_states=embeds,
            encoder_attention_mask=mask,
            timestep=(sigma.view(-1) * 1000.0 * timestep_scale).to(dtype=dtype),
            ref_latents=ref_pack,
            return_dict=False,
        )[0].float()
        loss = torch.nn.functional.mse_loss(pred, target) / args.grad_accum
        loss.backward()
        running += loss.item() * args.grad_accum; running_n += 1
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % args.log_every == 0 or opt_step == 1:
                avg_loss = running / max(1, running_n)
                elapsed = time.time() - t0
                print(f"step {opt_step}/{args.max_steps} loss={avg_loss:.4f} "
                      f"elapsed={elapsed:.0f}s", flush=True)
                metrics_file.write(json.dumps({
                    "step": opt_step,
                    "max_steps": args.max_steps,
                    "loss": round(avg_loss, 6),
                    "lr": args.lr,
                    "elapsed": round(elapsed, 1),
                    "timestamp": time.time(),
                }) + "\n")
                metrics_file.flush()
                running, running_n = 0.0, 0
            if args.save_every and opt_step % args.save_every == 0:
                save_adapter(f"step-{opt_step}")
            if args.sample_every and opt_step % args.sample_every == 0:
                generate_training_samples(model, base_config, paths, sample_items, args, device, dtype, opt_step)
                last_sample_step = opt_step
            if opt_step >= args.max_steps:
                break

    save_adapter("final")
    if args.sample_every and sample_items and last_sample_step != opt_step:
        generate_training_samples(model, base_config, paths, sample_items, args, device, dtype, opt_step)
    metrics_file.close()
    print("Done. Merge with training/merge_lora.py")


if __name__ == "__main__":
    main()
