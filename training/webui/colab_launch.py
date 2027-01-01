#!/usr/bin/env python3
"""One-command Colab launcher for DreamLite2 Studio.

Run from a Colab cell after uploading the training folder:

    !python /content/DreamLite2-Studio/training/webui/colab_launch.py --share

Optional flags:
    --download-models base|mobile|both|none   (default: none)
    --mount-drive / --no-mount-drive          (default: mount if possible)
    --share / --no-share                      (default: share)
    --port 7860
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM_DEFAULT = "/content/DreamLite2"
MODELS_DEFAULT = "/content/DreamLite2/models"


def log(msg: str) -> None:
    print(f"[studio] {msg}", flush=True)


def mount_drive() -> None:
    if Path("/content/drive/MyDrive").is_dir():
        log("Google Drive already mounted.")
        return
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        log(f"Drive mount skipped/failed ({type(e).__name__}: {e}). Mount it manually in a notebook cell if needed.")


def ensure_upstream(repo: Path) -> None:
    if (repo / "dreamlite2").is_dir():
        log(f"DreamLite2 upstream present: {repo}")
        return
    log(f"Cloning bytedance/DreamLite2 -> {repo}")
    repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/bytedance/DreamLite2.git", str(repo)],
        check=True,
    )


def download_models(which: str, models_dir: Path) -> None:
    if which == "none":
        return
    from huggingface_hub import snapshot_download
    targets = []
    if which in ("base", "both"):
        targets.append("DreamLite2-base")
    if which in ("mobile", "both"):
        targets.append("DreamLite2-mobile")
    for name in targets:
        dest = models_dir / name
        if dest.is_dir() and any(dest.iterdir()):
            log(f"Model already present: {dest}")
            continue
        log(f"Downloading {name} from ByteDance/DreamLite2 -> {models_dir}")
        models_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="ByteDance/DreamLite2",
            allow_patterns=[f"{name}/*"],
            local_dir=str(models_dir),
        )
        log(f"Downloaded {name} -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-models", choices=["none", "base", "mobile", "both"], default=os.environ.get("DL2_DOWNLOAD_MODELS", "none"))
    ap.add_argument("--mount-drive", dest="mount_drive", action="store_true", default=os.environ.get("DL2_MOUNT_DRIVE", "1") == "1")
    ap.add_argument("--no-mount-drive", dest="mount_drive", action="store_false")
    ap.add_argument("--share", dest="share", action="store_true", default=os.environ.get("GRADIO_SHARE", "1") == "1")
    ap.add_argument("--no-share", dest="share", action="store_false")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    ap.add_argument("--upstream", default=UPSTREAM_DEFAULT)
    args = ap.parse_args()

    if args.mount_drive:
        mount_drive()
    upstream = Path(args.upstream)
    ensure_upstream(upstream)
    download_models(args.download_models, Path(MODELS_DEFAULT))

    # Keep model defaults aligned with the actual Colab paths.
    os.environ.setdefault("DL2_REPO", str(upstream))
    os.environ["GRADIO_SHARE"] = "1" if args.share else "0"
    os.environ["GRADIO_SERVER_PORT"] = str(args.port)

    sys.path.insert(0, str(HERE))
    import backend
    import app as studio

    backend.default_paths = lambda: {
        **{
            "root": "/content/drive/MyDrive/DreamLite2-Training",
            "dreamlite_repo": str(upstream),
            "base_checkpoint": f"{MODELS_DEFAULT}/DreamLite2-base",
            "mobile_checkpoint": f"{MODELS_DEFAULT}/DreamLite2-mobile",
            "dataset_dir": "/content/drive/MyDrive/DreamLite2-Training/dataset",
            "adapter_dir": "/content/drive/MyDrive/DreamLite2-Training/adapters/run1",
            "cache_dir": "/content/drive/MyDrive/DreamLite2-Training/cache",
            "sample_dir": "/content/drive/MyDrive/DreamLite2-Training/samples",
            "merged_base_dir": "/content/drive/MyDrive/DreamLite2-Training/merged/base-lora",
            "merged_mobile_dir": "/content/drive/MyDrive/DreamLite2-Training/merged/mobile-lora",
            "android_dir": "/content/drive/MyDrive/DreamLite2-Training/android",
            "android_base_bundle": "/content/drive/MyDrive/DreamLite2-Training/android/base/DreamLite2-android-model-v1.bin",
            "inference_dir": "/content/drive/MyDrive/DreamLite2-Training/inference",
            "logs_dir": "/content/drive/MyDrive/DreamLite2-Training/logs",
        }
    }
    studio.DEFAULTS = backend.default_paths()

    log(f"Starting DreamLite2 Studio from {ROOT} (share={args.share}, port={args.port})")
    demo = studio.build_ui()
    demo.queue(default_concurrency_limit=4)
    launch_kwargs = getattr(demo, "_studio_launch_kwargs", {})
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, show_error=True, **launch_kwargs)


if __name__ == "__main__":
    main()
