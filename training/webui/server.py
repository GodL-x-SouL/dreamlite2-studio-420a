#!/usr/bin/env python3
"""FastAPI backend + static server for the ZenKit-based DreamLite2 Studio WebUI."""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import backend
import inference

DIST = HERE / "frontend" / "dist"
JOBS = backend.JobManager()
INF = inference.InferenceManager()

app = FastAPI(title="DreamLite2 Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def media_url(path: str) -> str:
    return "/api/media?path=" + quote(str(path), safe="")


def media_item(path: str, label: str | None = None) -> dict:
    return {"path": str(path), "url": media_url(path), "label": label or Path(str(path)).name}


def gallery_items(gallery: list) -> list[dict]:
    out = []
    for item in gallery or []:
        if isinstance(item, (list, tuple)):
            p = item[0]
            label = item[1] if len(item) > 1 else None
        else:
            p = item
            label = None
        out.append(media_item(p, label))
    return out


def job_public(job: backend.Job | None) -> dict | None:
    if job is None:
        return None
    running = job.running()
    return {
        "id": job.id,
        "kind": job.kind,
        "name": job.name,
        "running": running,
        "returncode": job.returncode if not running else None,
        "elapsed": round(job.elapsed(), 1),
        "log_path": str(job.log_path),
        "started": job.started,
    }


def latest_job(kind: str) -> backend.Job | None:
    matches = [j for j in JOBS.history if j.kind == kind]
    return matches[-1] if matches else None


def runtime_info() -> dict:
    return {
        "gpu": backend.gpu_info(),
        "drive_mounted": backend.drive_mounted(),
        "is_colab": backend.is_colab(),
        "repo_root": str(backend.REPO_ROOT),
        "app_dir": str(HERE),
    }


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


@app.get("/api/bootstrap")
def api_bootstrap():
    return {
        "defaults": backend.default_paths(),
        "runtime": runtime_info(),
        "active": job_public(JOBS.active()),
    }


@app.get("/api/status")
def api_status(
    train_output: str = "",
    sample_dir: str = "",
    inference_dir: str = "",
):
    metrics = backend.read_metrics(train_output) if train_output else []
    samples, sample_info = backend.latest_samples(sample_dir, train_output) if sample_dir or train_output else ([], "")
    recent = backend.list_inference_outputs(inference_dir) if inference_dir else []
    return {
        "active": job_public(JOBS.active()),
        "jobs": {
            "train": job_public(latest_job("train")),
            "merge": job_public(latest_job("merge")),
            "export": job_public(latest_job("export")),
        },
        "logs": {
            "train": backend.current_log(JOBS, "train"),
            "merge": backend.current_log(JOBS, "merge"),
            "export": backend.current_log(JOBS, "export"),
        },
        "metrics": metrics,
        "samples": gallery_items(samples),
        "sample_info": sample_info,
        "inference_recent": gallery_items(recent),
        "runtime": runtime_info(),
    }


@app.post("/api/workspace/apply-root")
def api_apply_root(body: dict = Body(...)):
    root = str(body.get("root", "")).strip() or backend.default_paths()["root"]
    vals = backend.apply_root_to_paths(root)
    return {
        "root": root,
        "subpaths": list(vals[:10]),
        "keys": [
            "dataset_dir", "adapter_dir", "cache_dir", "sample_dir",
            "merged_base_dir", "merged_mobile_dir", "android_dir",
            "android_base_bundle", "inference_dir", "logs_dir",
        ],
    }


@app.post("/api/workspace/prepare")
def api_prepare(body: dict = Body(...)):
    paths = body.get("paths", {}) or {}
    keys = [
        "root", "dataset_dir", "adapter_dir", "cache_dir", "sample_dir",
        "merged_base_dir", "merged_mobile_dir", "android_dir", "inference_dir", "logs_dir",
    ]
    rows = []
    created, existing, failed = [], [], []
    for key in keys:
        raw = str(paths.get(key, "") or "").strip()
        if not raw:
            continue
        p = backend.expand_path(raw)
        state = "missing"
        err = ""
        try:
            if p.exists():
                state = "exists"
                existing.append(str(p))
            else:
                p.mkdir(parents=True, exist_ok=True)
                state = "created"
                created.append(str(p))
        except Exception as e:
            state = "failed"
            err = f"{type(e).__name__}: {e}"
            failed.append(f"{p}: {err}")
        rows.append({"key": key, "path": str(p), "state": state, "error": err})
    base_bundle = str(paths.get("android_base_bundle", "") or "").strip()
    if base_bundle:
        try:
            backend.expand_path(base_bundle).parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            failed.append(f"{base_bundle}: {e}")
    message = f"Created {len(created)} folder(s), {len(existing)} already existed."
    if failed:
        message += " Errors: " + "; ".join(failed)
    return {"ok": not failed, "message": message, "rows": rows, "created": created, "existing": existing, "failed": failed}


@app.post("/api/workspace/validate")
def api_validate(body: dict = Body(...)):
    paths = body.get("paths", {}) or {}
    checks = []
    drive = backend.drive_mounted() if backend.is_colab() else None
    checks.append({
        "name": "Google Drive",
        "ok": drive is True if drive is not None else True,
        "note": "mounted at /content/drive" if drive else ("not mounted" if drive is not None else "not Colab (local filesystem)"),
    })
    repo = backend.expand_path(str(paths.get("dreamlite_repo", "")))
    checks.append({"name": "DreamLite2 repo", "ok": (repo / "dreamlite2").is_dir(), "note": str(repo)})
    for key in ("base_checkpoint", "mobile_checkpoint"):
        p = backend.expand_path(str(paths.get(key, "")))
        ok, note = backend._check_checkpoint(p)
        checks.append({"name": key, "ok": ok, "note": f"{p} ({note})"})
    ds = backend.expand_path(str(paths.get("dataset_dir", "")))
    meta = any((ds / n).is_file() for n in ("metadata.jsonl", "captions.jsonl", "pairs.jsonl"))
    imgs = 0
    if ds.is_dir():
        imgs = len([p for p in ds.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    checks.append({
        "name": "dataset",
        "ok": ds.is_dir() and (meta or imgs > 0),
        "note": f"{ds} · metadata={'yes' if meta else 'no'} · images={imgs}",
    })
    for key in ("adapter_dir", "merged_base_dir", "merged_mobile_dir", "android_dir", "inference_dir"):
        p = backend.expand_path(str(paths.get(key, "")))
        checks.append({"name": key, "ok": p.exists(), "note": str(p)})
    base_bin = backend.expand_path(str(paths.get("android_base_bundle", "")))
    checks.append({"name": "android_base_bundle", "ok": base_bin.is_file(), "note": f"{base_bin} (auto-download if missing)"})
    adapters = backend.scan_adapters(str(paths.get("root", "")))
    checks.append({"name": "adapters found", "ok": len(adapters) > 0, "note": ", ".join(adapters[:8]) if adapters else "none yet"})
    gpu = backend.gpu_info()
    checks.append({"name": "GPU", "ok": gpu["available"], "note": f"{gpu['name']} {gpu['vram']} · torch {gpu['torch']}".strip()})
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "runtime": runtime_info()}


@app.post("/api/workspace/mount-drive")
def api_mount_drive():
    message = backend.mount_drive()
    return {"message": message, "mounted": backend.drive_mounted()}


@app.post("/api/dataset/inspect")
def api_dataset_inspect(body: dict = Body(...)):
    path = str(body.get("path", ""))
    mode = str(body.get("mode", "generate"))
    summary, gallery, count = backend.inspect_dataset(path, mode)
    return {
        "summary": summary,
        "gallery": gallery_items(gallery),
        "count": count,
        "sample_prompts": backend.dataset_sample_prompts(path),
    }


@app.post("/api/train/start")
def api_train_start(cfg: dict = Body(...)):
    try:
        if JOBS.active() is not None:
            raise RuntimeError(f"Another job is already running: {JOBS.job.kind} / {JOBS.job.name}")
        INF.unload()
        out = str(cfg.get("output_dir", ""))
        log_dir = str(backend.expand_path(out) / "logs") if out else str(backend.expand_path(backend.default_paths()["logs_dir"]))
        cfg["run_name"] = str(cfg.get("run_name") or Path(out).name or "train")
        job = backend.start_training(cfg, JOBS, log_dir)
        return {"job": job_public(job)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}")


@app.post("/api/merge/start")
def api_merge_start(cfg: dict = Body(...)):
    try:
        if JOBS.active() is not None:
            raise RuntimeError(f"Another job is already running: {JOBS.job.kind} / {JOBS.job.name}")
        INF.unload()
        out = str(cfg.get("output", ""))
        log_dir = str(backend.expand_path(out).parent / "logs") if out else str(backend.expand_path(backend.default_paths()["logs_dir"]))
        cfg["name"] = str(cfg.get("name") or Path(out).name or "merge")
        job = backend.start_merge(cfg, JOBS, log_dir)
        return {"job": job_public(job)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}")


@app.post("/api/export/start")
def api_export_start(cfg: dict = Body(...)):
    try:
        if JOBS.active() is not None:
            raise RuntimeError(f"Another job is already running: {JOBS.job.kind} / {JOBS.job.name}")
        INF.unload()
        out = str(cfg.get("output", ""))
        log_dir = str(backend.expand_path(out).parent / "logs") if out else str(backend.expand_path(backend.default_paths()["logs_dir"]))
        cfg["name"] = str(cfg.get("name") or Path(out).name or "android-export")
        job = backend.start_export(cfg, JOBS, log_dir)
        return {"job": job_public(job)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}")


@app.post("/api/jobs/stop")
def api_stop_job():
    return {"message": JOBS.stop(), "active": job_public(JOBS.active())}


@app.post("/api/inference/generate")
def api_inference_generate(body: dict = Body(...)):
    try:
        if JOBS.active() is not None:
            raise RuntimeError(f"Another job is running ({JOBS.active().kind} / {JOBS.active().name}). Wait for it or stop it before inference.")
        ref_image = None
        ref_data = body.get("reference_image")
        if isinstance(ref_data, str) and ref_data.strip():
            raw = ref_data.strip()
            if raw.startswith("data:") and "," in raw:
                raw = raw.split(",", 1)[1]
            ref_image = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        saved, info = INF.generate(
            model_path=str(body.get("model_path", "")),
            adapter_path=str(body.get("adapter_path", "") or ""),
            scale=_safe_float(body.get("scale", 1.0), 1.0),
            pipeline_kind=str(body.get("pipeline_kind", "auto")),
            dreamlite_repo=str(body.get("dreamlite_repo", "")),
            merged_cache_dir=str(body.get("merged_cache_dir", "")),
            dtype=str(body.get("dtype", "auto")),
            prompt=str(body.get("prompt", "")),
            negative_prompt=str(body.get("negative_prompt", "") or ""),
            width=_safe_int(body.get("width", 1024), 1024),
            height=_safe_int(body.get("height", 1024), 1024),
            steps=_safe_int(body.get("steps", 20), 20),
            guidance=_safe_float(body.get("guidance", 7.5), 7.5),
            text_guidance=_safe_float(body.get("text_guidance", 4.0), 4.0),
            image_guidance=_safe_float(body.get("image_guidance", 1.5), 1.5),
            seed=_safe_int(body.get("seed", 42), 42),
            count=_safe_int(body.get("count", 1), 1),
            output_dir=str(body.get("output_dir", "")),
            reference_image=ref_image,
        )
        recent = backend.list_inference_outputs(str(body.get("output_dir", "")))
        return {"saved": [media_item(p) for p in saved], "info": info, "recent": gallery_items(recent)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}")


@app.post("/api/inference/unload")
def api_inference_unload():
    return {"message": INF.unload_status()}


@app.get("/api/media")
def api_media(path: str = Query(...)):
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    if p.suffix.lower() not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Only image media is served")
    return FileResponse(str(p))


if DIST.is_dir():
    assets = DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")


@app.get("/")
def index():
    idx = DIST / "index.html"
    if idx.is_file():
        return FileResponse(str(idx))
    return HTMLResponse(
        "<h1>DreamLite2 Studio</h1><p>Frontend is not built. Run <code>cd training/webui/frontend && npm install && npm run build</code>.</p>",
        status_code=503,
    )


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = DIST / full_path
    if candidate.is_file():
        return FileResponse(str(candidate))
    idx = DIST / "index.html"
    if idx.is_file():
        return FileResponse(str(idx))
    raise HTTPException(status_code=404, detail="Frontend not built")


def main():
    ap = argparse.ArgumentParser(description="DreamLite2 Studio server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = ap.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
