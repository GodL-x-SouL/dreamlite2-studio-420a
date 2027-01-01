#!/usr/bin/env python3
"""One-command Colab launcher for the ZenKit-based DreamLite2 Studio.

Run from a Colab cell after cloning the repo:

    !python /content/DreamLite2-Studio/training/webui/colab_launch.py --share

Optional flags:
    --download-models base|mobile|both|none   (default: none)
    --mount-drive / --no-mount-drive          (default: mount if possible)
    --share / --no-share                      (default: no share; --share opens a cloudflared quick tunnel)
    --port 7860
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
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


def ensure_frontend() -> None:
    dist = HERE / "frontend" / "dist" / "index.html"
    if dist.is_file():
        log(f"Frontend build present: {dist.parent}")
        return
    frontend = HERE / "frontend"
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        raise RuntimeError("Frontend dist is missing and npm is not installed; commit frontend/dist or install Node.js.")
    log("Frontend dist missing; running npm install + build")
    subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=str(frontend), check=True)
    subprocess.run([npm, "run", "build"], cwd=str(frontend), check=True)


def start_cloudflared(port: int) -> subprocess.Popen | None:
    """Start a cloudflared quick tunnel and print the public URL when it appears."""
    if platform.system().lower() != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        log("cloudflared auto-tunnel is only wired for Linux x86_64; skipping.")
        return None
    cache = Path.home() / ".cache" / "dreamlite-studio"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / "cloudflared"
    if not binary.is_file():
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        log("Downloading cloudflared for the public tunnel...")
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=90) as r, open(binary, "wb") as f:
                shutil.copyfileobj(r, f)
            binary.chmod(0o755)
        except Exception as e:
            log(f"Could not download cloudflared: {type(e).__name__}: {e}")
            return None
    proc = subprocess.Popen(
        [str(binary), "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )

    def pump():
        found = False
        try:
            for line in proc.stdout or []:
                clean = line.strip()
                if clean:
                    print(f"[tunnel] {clean}", flush=True)
                if not found:
                    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", clean)
                    if m:
                        found = True
                        print(f"\nPUBLIC_URL={m.group(0)}\n", flush=True)
        except Exception:
            pass

    threading.Thread(target=pump, daemon=True).start()
    return proc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-models", choices=["none", "base", "mobile", "both"], default=os.environ.get("DL2_DOWNLOAD_MODELS", "none"))
    ap.add_argument("--mount-drive", dest="mount_drive", action="store_true", default=os.environ.get("DL2_MOUNT_DRIVE", "1") == "1")
    ap.add_argument("--no-mount-drive", dest="mount_drive", action="store_false")
    ap.add_argument("--share", dest="share", action="store_true", default=os.environ.get("DL2_SHARE", "0") == "1")
    ap.add_argument("--no-share", dest="share", action="store_false")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860"))))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--upstream", default=UPSTREAM_DEFAULT)
    args = ap.parse_args()

    if args.mount_drive:
        mount_drive()
    ensure_upstream(Path(args.upstream))
    download_models(args.download_models, Path(MODELS_DEFAULT))
    ensure_frontend()

    os.environ.setdefault("DL2_REPO", args.upstream)
    os.environ["STUDIO_PORT"] = str(args.port)

    sys.path.insert(0, str(HERE))
    import server

    # Keep model defaults aligned with the actual Colab paths.
    original_defaults = server.backend.default_paths

    def colab_defaults():
        d = original_defaults()
        d["dreamlite_repo"] = str(args.upstream)
        d["base_checkpoint"] = f"{MODELS_DEFAULT}/DreamLite2-base"
        d["mobile_checkpoint"] = f"{MODELS_DEFAULT}/DreamLite2-mobile"
        return d

    server.backend.default_paths = colab_defaults

    tunnel = None
    if args.share:
        tunnel = start_cloudflared(args.port)
        time.sleep(1.0)

    log(f"Starting DreamLite2 Studio (ZenKit Vue + FastAPI) on http://{args.host}:{args.port}")
    try:
        import uvicorn
        uvicorn.run(server.app, host=args.host, port=args.port, log_level="info")
    finally:
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
