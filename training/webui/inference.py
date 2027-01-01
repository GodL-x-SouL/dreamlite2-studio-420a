"""Inference Studio backend: lazy DreamLite2 pipeline loading and generation."""

from __future__ import annotations

import datetime as _dt
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    from . import backend
except ImportError:
    import backend


def _torch():
    import torch
    return torch


def _find_safetensors(path: Path) -> Path:
    if path.is_file() and path.suffix == ".safetensors":
        return path
    for cand in [path / "transformer" / backend.WEIGHT_FILE, path / backend.WEIGHT_FILE]:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Transformer weights not found under {path}")


def _is_mobile_path(path: str, kind: str) -> bool:
    if kind in ("base", "mobile"):
        return kind == "mobile"
    return "mobile" in path.lower()


class InferenceManager:
    def __init__(self):
        self.pipe = None
        self.key: str | None = None
        self.model_used: str | None = None
        self.kind: str | None = None

    def unload(self) -> None:
        self.pipe = None
        self.key = None
        self.model_used = None
        self.kind = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _merge_adapter_to_cache(
        self,
        base_checkpoint: str,
        adapter_path: str,
        scale: float,
        dtype: str,
        merged_cache_dir: str,
        dreamlite_repo: str,
    ) -> str:
        base = backend.expand_path(base_checkpoint)
        adapter = backend.expand_path(adapter_path)
        if not (adapter / "adapter_config.json").is_file():
            raise RuntimeError(f"Adapter folder missing adapter_config.json: {adapter}")
        cache_root = backend.expand_path(merged_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        kind = "mobile" if _is_mobile_path(str(base), "auto") else "base"
        safe_adapter = "".join(c if c.isalnum() or c in "-_" else "_" for c in adapter.name)[:36]
        safe_base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base.name)[:28]
        out = cache_root / f"infer_{safe_base}_{safe_adapter}_s{scale:g}_{dtype}"
        stamp = out / ".merge_stamp.json"
        stamp_data = {
            "adapter": str(adapter),
            "adapter_config_mtime": (adapter / "adapter_config.json").stat().st_mtime,
            "base": str(base),
            "scale": float(scale),
            "dtype": dtype,
        }
        if stamp.is_file() and (out / "transformer" / backend.WEIGHT_FILE).is_file():
            try:
                old = json.loads(stamp.read_text(encoding="utf-8"))
                if old == stamp_data:
                    return str(out)
            except Exception:
                pass
        cmd = [
            sys.executable, str(backend.MERGE_SCRIPT),
            "--checkpoint", str(base),
            "--adapter", str(adapter),
            "--output", str(out),
            "--dreamlite_repo", str(backend.expand_path(dreamlite_repo)),
            "--scale", str(float(scale)),
            "--dtype", dtype if dtype in ("bf16", "fp16", "fp32") else "bf16",
            "--mode", "bundle",
            "--overwrite",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Adapter merge failed: {(proc.stdout + proc.stderr)[-1500:]}")
        stamp.write_text(json.dumps(stamp_data, indent=2), encoding="utf-8")
        return str(out)

    def load(
        self,
        model_path: str,
        dreamlite_repo: str,
        dtype: str = "auto",
        pipeline_kind: str = "auto",
    ) -> str:
        torch = _torch()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for DreamLite2 inference. In Colab choose Runtime → Change runtime type → T4 GPU.")
        model = backend.expand_path(model_path)
        _find_safetensors(model)
        repo = backend.expand_path(dreamlite_repo)
        if not (repo / "dreamlite2").is_dir():
            raise RuntimeError(f"DreamLite2 repo not found: {repo}")
        if dtype == "auto":
            major = torch.cuda.get_device_capability()[0]
            torch_dtype = torch.bfloat16 if major >= 8 else torch.float16
            dtype_name = "bf16" if major >= 8 else "fp16"
        elif dtype == "bf16":
            torch_dtype = torch.bfloat16
            dtype_name = "bf16"
        elif dtype == "fp16":
            torch_dtype = torch.float16
            dtype_name = "fp16"
        else:
            torch_dtype = torch.float32
            dtype_name = "fp32"
        kind = "mobile" if _is_mobile_path(str(model), pipeline_kind) else "base"
        key = f"{model}|{dtype_name}|{kind}"
        if self.pipe is not None and self.key == key:
            return f"Model already loaded: {model} ({kind}, {dtype_name})"
        self.unload()
        repo_str = str(repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from dreamlite2 import DreamLite2MobilePipeline, DreamLite2Pipeline
        cls = DreamLite2MobilePipeline if kind == "mobile" else DreamLite2Pipeline
        t0 = time.time()
        pipe = cls.from_pretrained(str(model), dtype=torch_dtype, device_backend="cuda").to("cuda")
        self.pipe = pipe
        self.key = key
        self.model_used = str(model)
        self.kind = kind
        return f"Loaded {kind} model ({dtype_name}) in {time.time() - t0:.1f}s: {model}"

    def generate(
        self,
        *,
        model_path: str,
        adapter_path: str,
        scale: float,
        pipeline_kind: str,
        dreamlite_repo: str,
        merged_cache_dir: str,
        dtype: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        text_guidance: float,
        image_guidance: float,
        seed: int,
        count: int,
        output_dir: str,
        reference_image=None,
    ) -> tuple[list[str], str]:
        torch = _torch()
        if not prompt or not prompt.strip():
            raise RuntimeError("Enter a prompt first.")
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise RuntimeError("Width and height must be positive multiples of 32.")
        model_path = model_path.strip()
        if not model_path:
            raise RuntimeError("Enter an inference model path.")
        model_for_load = model_path
        merge_note = ""
        if adapter_path and adapter_path.strip():
            model_for_load = self._merge_adapter_to_cache(
                model_path, adapter_path.strip(), float(scale), dtype if dtype in ("bf16", "fp16", "fp32") else "bf16",
                merged_cache_dir, dreamlite_repo,
            )
            merge_note = f"Adapter merged into cache: {model_for_load}"
        load_msg = self.load(model_for_load, dreamlite_repo, dtype=dtype, pipeline_kind=pipeline_kind)
        pipe = self.pipe
        kind = self.kind or "base"
        out_dir = backend.expand_path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        saved: list[str] = []
        t0 = time.time()
        ref_image = None
        if reference_image is not None:
            from PIL import Image
            if isinstance(reference_image, str):
                ref_image = Image.open(reference_image).convert("RGB")
            elif hasattr(reference_image, "convert"):
                ref_image = reference_image.convert("RGB")
            elif isinstance(reference_image, dict) and reference_image.get("path"):
                ref_image = Image.open(reference_image["path"]).convert("RGB")
        for i in range(max(1, int(count))):
            image_seed = int(seed) + i
            generator = torch.Generator().manual_seed(image_seed)
            with torch.no_grad():
                if ref_image is not None:
                    img = pipe(
                        prompt=prompt.strip(),
                        image=ref_image,
                        generator=generator,
                        height=int(height), width=int(width),
                        num_inference_steps=int(steps),
                        text_guidance_scale=float(text_guidance),
                        image_guidance_scale=float(image_guidance),
                    )[0]
                else:
                    img = pipe(
                        prompt=prompt.strip(),
                        generator=generator,
                        height=int(height), width=int(width),
                        num_inference_steps=int(steps),
                        guidance_scale=float(guidance),
                    )[0]
            fn = f"infer_{stamp}_seed{image_seed}.png"
            path = out_dir / fn
            img.save(path)
            meta = {
                "file": fn,
                "model": self.model_used,
                "pipeline_kind": kind,
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt,
                "width": int(width), "height": int(height),
                "steps": int(steps), "guidance": float(guidance),
                "text_guidance": float(text_guidance), "image_guidance": float(image_guidance),
                "seed": image_seed, "mode": "edit" if ref_image is not None else "t2i",
                "adapter": adapter_path or None, "scale": float(scale) if adapter_path else None,
                "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
            }
            (out_dir / f"infer_{stamp}_seed{image_seed}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            saved.append(str(path))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        info = (
            f"{load_msg}\n{merge_note}\n"
            f"Generated {len(saved)} image(s) in {time.time() - t0:.1f}s · {width}×{height} · "
            f"{steps} steps · seed {seed} · saved to {out_dir}"
        ).strip()
        return saved, info

    def unload_status(self) -> str:
        self.unload()
        return "Inference model unloaded; GPU memory released."
