"""Backend helpers for DreamLite2 Studio (paths, jobs, logs, samples, charts)."""

from __future__ import annotations

import datetime as _dt
import html
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = REPO_ROOT / "training" / "train_lora.py"
MERGE_SCRIPT = REPO_ROOT / "training" / "merge_lora.py"
EXPORT_SCRIPT = REPO_ROOT / "training" / "export_android_dlpk.py"
WEIGHT_FILE = "diffusion_pytorch_model.safetensors"
ANDROID_REPO = "Tommyksjw82/DreamLite2-mobile-android-onnx"
ANDROID_FILE = "DreamLite2-android-model-v1.bin"


def default_paths() -> dict[str, str]:
    root = str(os.environ.get("DL2_WORKSPACE_ROOT", "/content/drive/MyDrive/DreamLite2-Training")).strip().rstrip("/") or "/content/drive/MyDrive/DreamLite2-Training"
    repo = str(os.environ.get("DL2_REPO", "/content/DreamLite2")).strip().rstrip("/") or "/content/DreamLite2"
    models = str(os.environ.get("DL2_MODELS_DIR", f"{repo}/models")).strip().rstrip("/") or f"{repo}/models"
    return {
        "root": root,
        "dreamlite_repo": repo,
        "base_checkpoint": f"{models}/DreamLite2-base",
        "mobile_checkpoint": f"{models}/DreamLite2-mobile",
        "dataset_dir": f"{root}/dataset",
        "adapter_dir": f"{root}/adapters/run1",
        "cache_dir": f"{root}/cache",
        "sample_dir": f"{root}/samples",
        "merged_base_dir": f"{root}/merged/base-lora",
        "merged_mobile_dir": f"{root}/merged/mobile-lora",
        "android_dir": f"{root}/android",
        "android_base_bundle": f"{root}/android/base/{ANDROID_FILE}",
        "inference_dir": f"{root}/inference",
        "logs_dir": f"{root}/logs",
    }


def expand_path(value: str) -> Path:
    return Path(str(value).strip()).expanduser()


def is_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def drive_mounted() -> bool:
    return Path("/content/drive/MyDrive").is_dir()


def mount_drive() -> str:
    if not is_colab():
        return "Not running in Colab; mount/path handling is managed by your local OS."
    if drive_mounted():
        return "Google Drive is already mounted at /content/drive."
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        return "Google Drive mounted at /content/drive." if drive_mounted() else "Mount command returned; check /content/drive."
    except Exception as e:
        return f"Could not mount Google Drive automatically: {type(e).__name__}: {e}. Run `from google.colab import drive; drive.mount('/content/drive')` in the notebook first."


def gpu_info() -> dict:
    info = {"available": False, "name": "CPU", "vram": "", "torch": ""}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["available"] = True
            info["name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram"] = f"{props.total_memory / (1024 ** 3):.1f} GB"
            return info
    except Exception:
        pass
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            line = r.stdout.strip().splitlines()[0]
            info["available"] = True
            info["name"] = line.split(",")[0].strip()
            info["vram"] = line.split(",")[1].strip() if "," in line else ""
    except Exception:
        pass
    return info


def prepare_directories(paths: dict[str, str]) -> str:
    keys = [
        "root", "dataset_dir", "adapter_dir", "cache_dir", "sample_dir",
        "merged_base_dir", "merged_mobile_dir", "android_dir", "inference_dir", "logs_dir",
    ]
    created, existing, failed = [], [], []
    for key in keys:
        raw = paths.get(key, "")
        if not raw:
            continue
        p = expand_path(raw)
        try:
            if p.exists():
                existing.append(p)
            else:
                p.mkdir(parents=True, exist_ok=True)
                created.append(p)
        except Exception as e:
            failed.append(f"{p}: {e}")
    base_bundle = paths.get("android_base_bundle", "")
    if base_bundle:
        try:
            expand_path(base_bundle).parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            failed.append(f"{base_bundle}: {e}")
    rows = []
    for key in keys:
        raw = paths.get(key, "")
        if not raw:
            continue
        p = expand_path(raw)
        state = "exists" if p.exists() else "missing"
        cls = "ok" if p.exists() else "warn"
        rows.append(f'<div class="zen-pill {cls}">{key}: {html.escape(str(p))} · {state}</div>')
    msg = f"Created {len(created)} folder(s), {len(existing)} already existed."
    if failed:
        msg += " Errors: " + "; ".join(failed)
    return f'<div class="zen-banner"><b>{html.escape(msg)}</b></div><div class="zen-banner">' + "".join(rows) + "</div>"


def apply_root_to_paths(root: str) -> tuple[str, str, str, str, str, str, str, str, str, str, str, str]:
    root = root.strip().rstrip("/")
    return (
        f"{root}/dataset",
        f"{root}/adapters/run1",
        f"{root}/cache",
        f"{root}/samples",
        f"{root}/merged/base-lora",
        f"{root}/merged/mobile-lora",
        f"{root}/android",
        f"{root}/android/base/{ANDROID_FILE}",
        f"{root}/inference",
        f"{root}/logs",
        root,
        f"{root}/dataset",
    )


def _check_checkpoint(path: Path) -> tuple[bool, str]:
    if not path.is_dir():
        return False, "directory missing"
    if (path / "transformer" / WEIGHT_FILE).is_file():
        return True, "bundle ok"
    if (path / WEIGHT_FILE).is_file():
        return True, "transformer file ok"
    return False, "no transformer weights found"


def validate_paths(paths: dict[str, str]) -> str:
    checks = []
    root = expand_path(paths.get("root", ""))
    drive = drive_mounted() if is_colab() else None
    checks.append(("Google Drive", drive is True if drive is not None else True, "mounted at /content/drive" if drive else "not mounted"))
    repo = expand_path(paths.get("dreamlite_repo", ""))
    checks.append(("DreamLite2 repo", (repo / "dreamlite2").is_dir(), str(repo)))
    for key in ("base_checkpoint", "mobile_checkpoint"):
        ok, note = _check_checkpoint(expand_path(paths.get(key, "")))
        checks.append((key, ok, f"{paths.get(key)} ({note})"))
    ds = expand_path(paths.get("dataset_dir", ""))
    meta = any((ds / n).is_file() for n in ("metadata.jsonl", "captions.jsonl", "pairs.jsonl"))
    imgs = len([p for p in ds.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]) if ds.is_dir() else 0
    checks.append(("dataset", ds.is_dir() and (meta or imgs > 0), f"{ds} · metadata={'yes' if meta else 'no'} · images={imgs}"))
    for key in ("adapter_dir", "merged_base_dir", "merged_mobile_dir", "android_dir", "inference_dir"):
        p = expand_path(paths.get(key, ""))
        checks.append((key, p.exists(), str(p)))
    base_bin = expand_path(paths.get("android_base_bundle", ""))
    checks.append(("android_base_bundle", base_bin.is_file(), f"{base_bin} (auto-download if missing)"))
    adapters = scan_adapters(paths.get("root", ""))
    checks.append(("adapters found", len(adapters) > 0, ", ".join(adapters[:8]) if adapters else "none yet"))
    gpu = gpu_info()
    checks.append(("GPU", gpu["available"], f"{gpu['name']} {gpu['vram']} · torch {gpu['torch']}".strip()))
    rows = []
    for name, ok, note in checks:
        cls = "ok" if ok else "warn"
        rows.append(f'<div class="zen-pill {cls}">{html.escape(name)}: {html.escape(note)}</div>')
    return '<div class="zen-banner">' + "".join(rows) + "</div>"


def scan_adapters(root: str, limit: int = 40) -> list[str]:
    base = expand_path(root)
    if not base.is_dir():
        return []
    found = []
    for p in sorted(base.rglob("adapter_config.json")):
        found.append(str(p.parent))
        if len(found) >= limit:
            break
    return found


def scan_checkpoints(paths: dict[str, str]) -> list[str]:
    found = []
    for key in ("base_checkpoint", "mobile_checkpoint"):
        p = expand_path(paths.get(key, ""))
        if p.is_dir():
            found.append(str(p))
    root = expand_path(paths.get("root", ""))
    if root.is_dir():
        for p in sorted(root.glob("merged/*")):
            if p.is_dir():
                found.append(str(p))
        for p in sorted(root.glob("**/transformer/" + WEIGHT_FILE))[:20]:
            parent = p.parent.parent
            if str(parent) not in found:
                found.append(str(parent))
    return found


def dataset_sample_prompts(path: str) -> list[str]:
    """Read dataset-provided preview prompts (sampler_prompts.txt / .json)."""
    data_dir = expand_path(path)
    if not data_dir.is_dir():
        return []
    prompts: list[str] = []
    for name in ("sampler_prompts.txt", "sample_prompts.txt"):
        candidate = data_dir / name
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    prompts.append(line)
            if prompts:
                return prompts
    candidate = data_dir / "sampler_prompts.json"
    if candidate.is_file():
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            for item in payload if isinstance(payload, list) else []:
                text = item.get("prompt") if isinstance(item, dict) else item
                if isinstance(text, str) and text.strip():
                    prompts.append(text.strip())
        except Exception:
            pass
    return prompts


def inspect_dataset(path: str, mode: str = "generate", limit: int = 16) -> tuple[str, list[tuple[str, str]], str]:
    data_dir = expand_path(path)
    if not data_dir.is_dir():
        return f"Dataset folder does not exist: {data_dir}", [], "0"
    meta_path = next((data_dir / n for n in ("metadata.jsonl", "captions.jsonl", "pairs.jsonl") if (data_dir / n).is_file()), None)
    rows = []
    if meta_path is not None:
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        source = meta_path.name
    else:
        for img in sorted(p for p in data_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}):
            txt = img.with_suffix(".txt")
            caption = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
            rows.append({"file": img.name, "text": caption})
        source = "image sidecars"
    gallery = []
    missing = 0
    missing_examples = []
    for row in rows:
        caption = row.get("text") or row.get("caption") or row.get("prompt") or ""
        if mode == "edit" or row.get("source"):
            target = row.get("target") or row.get("file") or row.get("image")
            src = row.get("source")
            if target and not (data_dir / target).is_file():
                missing += 1
                if len(missing_examples) < 3:
                    missing_examples.append(target)
                continue
            if src and not (data_dir / src).is_file():
                missing += 1
                if len(missing_examples) < 3:
                    missing_examples.append(src)
                continue
            if target and len(gallery) < limit:
                gallery.append((str(data_dir / target), caption[:120]))
        else:
            f = row.get("file") or row.get("image") or row.get("target")
            if not f or not (data_dir / f).is_file():
                missing += 1
                if len(missing_examples) < 3:
                    missing_examples.append(str(f))
                continue
            if len(gallery) < limit:
                gallery.append((str(data_dir / f), caption[:120]))
    summary = (
        f"**Dataset:** `{data_dir}`  \n"
        f"**Source:** {source} · **samples:** {len(rows)} · **mode:** {mode} · **missing files:** {missing}"
    )
    if missing_examples:
        summary += "  \nMissing examples: `" + "`, `".join(missing_examples) + "`"
    if rows:
        avg_words = sum(len(str(r.get("text") or r.get("caption") or r.get("prompt") or "").split()) for r in rows) / max(1, len(rows))
        summary += f" · **avg caption words:** {avg_words:.1f}"
    preview_prompts = dataset_sample_prompts(path)
    if preview_prompts:
        summary += f" · **preview prompts:** {len(preview_prompts)} (`sampler_prompts.txt`)"
    if not rows:
        summary += "\n\nNo `metadata.jsonl` or image files found. Expected `metadata.jsonl` rows like `{\"file\": \"x.jpg\", \"text\": \"caption\"}` or image + `.txt` sidecars."
    return summary, gallery, str(len(rows))


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    id: str
    kind: str
    name: str
    cmd: list[str]
    cwd: Path
    log_path: Path
    started: float
    proc: subprocess.Popen | None = None
    returncode: int | None = None

    def running(self) -> bool:
        if self.proc is None:
            return False
        rc = self.proc.poll()
        if rc is not None:
            self.returncode = rc
            return False
        return True

    def elapsed(self) -> float:
        return time.time() - self.started


class JobManager:
    def __init__(self):
        self.job: Job | None = None
        self.history: list[Job] = []

    def active(self) -> Job | None:
        if self.job is not None and self.job.running():
            return self.job
        return None

    def start(self, kind: str, name: str, cmd: list[str], cwd: Path, log_dir: Path) -> Job:
        if self.active() is not None:
            raise RuntimeError(f"Another job is already running: {self.job.kind} / {self.job.name}")
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40] or kind
        log_path = log_dir / f"{stamp}_{kind}_{safe}.log"
        logf = open(log_path, "w", encoding="utf-8")
        logf.write("$ " + " ".join(str(c) for c in cmd) + "\n\n")
        logf.flush()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), stdout=logf, stderr=subprocess.STDOUT,
            text=True, env=env, start_new_session=(os.name != "nt"),
        )
        job = Job(
            id=f"{stamp}-{kind}", kind=kind, name=name, cmd=cmd, cwd=cwd,
            log_path=log_path, started=time.time(), proc=proc,
        )
        self.job = job
        self.history.append(job)
        return job

    def stop(self) -> str:
        job = self.active()
        if job is None or job.proc is None:
            return "No active job to stop."
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(job.proc.pid), signal.SIGTERM)
            else:
                job.proc.terminate()
            try:
                job.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(os.getpgid(job.proc.pid), signal.SIGKILL)
                else:
                    job.proc.kill()
            job.returncode = job.proc.poll()
            return f"Stopped {job.kind} job ({job.name})."
        except Exception as e:
            return f"Stop failed: {e}"

    def status_html(self, kind: str | None = None) -> str:
        job = self.job
        if job is None:
            return '<div class="zen-banner"><span class="zen-pill">idle</span> No job has been started yet.</div>'
        if kind is not None and job.kind != kind:
            active = self.active()
            if active is None:
                return f'<div class="zen-banner"><span class="zen-pill">idle</span> Last {html.escape(job.kind)} job finished (rc={job.returncode}).</div>'
            return f'<div class="zen-banner"><span class="zen-pill warn">busy</span> Another job is active: {html.escape(active.kind)} / {html.escape(active.name)}</div>'
        if job.running():
            return (
                f'<div class="zen-banner"><span class="zen-pill ok">running</span> '
                f'<b>{html.escape(job.kind)}</b> · {html.escape(job.name)} · {job.elapsed():.0f}s · log: '
                f'<code>{html.escape(str(job.log_path))}</code></div>'
            )
        rc = job.returncode if job.returncode is not None else (job.proc.poll() if job.proc else None)
        cls = "ok" if rc == 0 else "danger"
        label = "finished" if rc == 0 else f"exited {rc}"
        return (
            f'<div class="zen-banner"><span class="zen-pill {cls}">{label}</span> '
            f'<b>{html.escape(job.kind)}</b> · {html.escape(job.name)} · {job.elapsed():.0f}s · log: '
            f'<code>{html.escape(str(job.log_path))}</code></div>'
        )


def read_log(path: Path | str | None, tail_chars: int = 30000) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            if size > tail_chars:
                f.seek(size - tail_chars)
            data = f.read().decode("utf-8", errors="replace")
        if size > tail_chars:
            data = "… (earlier log truncated) …\n" + data
        return data
    except Exception as e:
        return f"Could not read log: {e}"


def current_log(jobs: JobManager, kind: str | None = None) -> str:
    job = jobs.job
    if job is None:
        return ""
    if kind is not None and job.kind != kind:
        # show the most recent job of this kind if any
        matches = [j for j in jobs.history if j.kind == kind]
        if not matches:
            return ""
        job = matches[-1]
    return read_log(job.log_path)


def read_metrics(output_dir: str | Path) -> list[dict]:
    p = expand_path(str(output_dir)) / "metrics.jsonl"
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def loss_chart_html(metrics: list[dict]) -> str:
    if not metrics:
        return (
            '<div class="zen-card-2"><div class="zen-eyebrow">loss curve</div>'
            '<div class="zen-muted">Metrics will appear here after the first log step '
            '(`metrics.jsonl` in the adapter output folder).</div></div>'
        )
    pts = [(float(m.get("step", i + 1)), float(m.get("loss", 0.0))) for i, m in enumerate(metrics)]
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 240, 48, 16, 18, 30
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin, xmax = min(xs), max(xs)
    if xmax == xmin:
        xmax = xmin + 1
    ymin, ymax = min(ys), max(ys)
    if ymax == ymin:
        ymax = ymin + 0.001
    span = ymax - ymin
    ymin -= span * 0.08
    ymax += span * 0.08

    def sx(x):
        return pad_l + (x - xmin) / (xmax - xmin) * (w - pad_l - pad_r)

    def sy(y):
        return pad_t + (ymax - y) / (ymax - ymin) * (h - pad_t - pad_b)

    coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
    area = f"{sx(xs[0]):.1f},{h - pad_b:.1f} " + coords + f" {sx(xs[-1]):.1f},{h - pad_b:.1f}"
    grid = []
    for i in range(4):
        y = pad_t + i * (h - pad_t - pad_b) / 3
        val = ymax - i * (ymax - ymin) / 3
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#2a2f3a" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l - 7}" y="{y + 4:.1f}" text-anchor="end" fill="#98a2b3" font-size="10" font-family="monospace">{val:.3f}</text>')
    grid.append(f'<text x="{pad_l}" y="{h - 8}" fill="#98a2b3" font-size="10" font-family="monospace">step {int(xmin)}</text>')
    grid.append(f'<text x="{w - pad_r}" y="{h - 8}" text-anchor="end" fill="#98a2b3" font-size="10" font-family="monospace">step {int(xmax)}</text>')
    last = pts[-1]
    return (
        '<div class="zen-card-2 zen-chart"><div class="zen-eyebrow">loss curve · '
        f'{len(pts)} points · last step {int(last[0])} · loss {last[1]:.4f}</div>'
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Training loss curve">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="6" fill="#0b0d12"/>'
        + "".join(grid)
        + f'<polygon points="{area}" fill="rgba(242,184,75,0.10)"/>'
        + f'<polyline points="{coords}" fill="none" stroke="#f2b84b" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        + f'<circle cx="{sx(last[0]):.1f}" cy="{sy(last[1]):.1f}" r="3.5" fill="#f2b84b"/>'
        + "</svg></div>"
    )


def latest_samples(sample_dir: str, output_dir: str = "") -> tuple[list[tuple[str, str]], str]:
    candidates = [expand_path(sample_dir)] if sample_dir else []
    if output_dir:
        candidates.append(expand_path(output_dir) / "samples")
    for root in candidates:
        if not root.is_dir():
            continue
        latest = root / "latest.json"
        if latest.is_file():
            try:
                manifest = json.loads(latest.read_text(encoding="utf-8"))
                step = manifest.get("step")
                prompts = manifest.get("prompts", [])
                files = manifest.get("files", [])
                step_dir = root / f"step-{int(step):06d}"
                items = []
                for i, fn in enumerate(files):
                    p = step_dir / fn
                    if p.is_file():
                        prompt = prompts[i] if i < len(prompts) else ""
                        items.append((str(p), f"step {step} · {prompt[:90]}"))
                if items:
                    info = (
                        f"**Latest preview:** step {step} · {len(items)} image(s) · "
                        f"{manifest.get('seconds', '?')}s · {manifest.get('steps')} steps · "
                        f"guidance {manifest.get('guidance')} · seed {manifest.get('seed')}"
                    )
                    return items, info
            except Exception:
                pass
        step_dirs = sorted(root.glob("step-*"))
        if step_dirs:
            d = step_dirs[-1]
            manifest_p = d / "manifest.json"
            manifest = {}
            if manifest_p.is_file():
                try:
                    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            prompts = manifest.get("prompts", [])
            files = sorted(d.glob("*.png"))
            items = [(str(p), f"{d.name} · {(prompts[i] if i < len(prompts) else '')[:90]}") for i, p in enumerate(files)]
            if items:
                return items, f"**Latest preview folder:** {d} · {len(items)} image(s)"
    return [], "No preview samples yet. Set `sample every` > 0 and add prompts, then start training."


def list_inference_outputs(output_dir: str, limit: int = 18) -> list[tuple[str, str]]:
    d = expand_path(output_dir)
    if not d.is_dir():
        return []
    files = sorted(
        [p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )[:limit]
    return [(str(p), p.name) for p in files]


def runtime_banner(jobs: JobManager, drive: bool) -> str:
    gpu = gpu_info()
    job = jobs.active()
    job_pill = f'<span class="zen-pill ok">running {html.escape(job.kind)} · {job.elapsed():.0f}s</span>' if job else '<span class="zen-pill">idle</span>'
    gpu_pill = (
        f'<span class="zen-pill ok">GPU {html.escape(gpu["name"])} · {html.escape(gpu["vram"])}</span>'
        if gpu["available"] else '<span class="zen-pill danger">no CUDA GPU detected</span>'
    )
    drive_pill = (
        '<span class="zen-pill ok">Google Drive mounted</span>'
        if drive else '<span class="zen-pill warn">Google Drive not mounted</span>'
    )
    return f'<div class="zen-banner">{gpu_pill}{drive_pill}{job_pill}<span class="zen-pill">scripts: {html.escape(str(REPO_ROOT))}</span></div>'


# --------------------------------------------------------------------------- #
# Command builders / job starters
# --------------------------------------------------------------------------- #
def _base_python() -> str:
    return sys.executable


def start_training(cfg: dict, jobs: JobManager, log_dir: str) -> Job:
    if jobs.active() is not None:
        raise RuntimeError(f"Another job is already running: {jobs.job.kind} / {jobs.job.name}")
    raw_data_dir = cfg.get("data_dir") or cfg.get("dataset_dir") or ""
    if not str(raw_data_dir).strip():
        raise RuntimeError("Dataset directory is empty; set it in the Workspace or Train tab.")
    data_dir = expand_path(str(raw_data_dir))
    if not data_dir.is_dir():
        raise RuntimeError(f"Dataset folder does not exist: {data_dir}")
    checkpoint = expand_path(cfg["checkpoint"])
    ok, note = _check_checkpoint(checkpoint)
    if not ok:
        raise RuntimeError(f"Training checkpoint invalid: {checkpoint} ({note})")
    repo = expand_path(cfg["dreamlite_repo"])
    if not (repo / "dreamlite2").is_dir():
        raise RuntimeError(f"DreamLite2 repo not found (expected dreamlite2/ inside): {repo}")
    output_dir = expand_path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    image_fit = str(cfg.get("image_fit", "pad") or "pad")
    if image_fit not in {"pad", "crop", "stretch"}:
        raise RuntimeError(f"Invalid image_fit: {image_fit!r} (use pad, crop or stretch)")
    sample_dir = expand_path(cfg["sample_dir"]) if cfg.get("sample_dir") else output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = expand_path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        _base_python(), str(TRAIN_SCRIPT),
        "--model_dir", str(checkpoint),
        "--dreamlite2_repo", str(repo),
        "--mode", str(cfg.get("mode", "generate")),
        "--data_dir", str(data_dir),
        "--output_dir", str(output_dir),
        "--resolution", str(int(cfg.get("resolution", 1024))),
        "--image_fit", image_fit,
        "--rank", str(int(cfg.get("rank", 16))),
        "--dropout", str(float(cfg.get("dropout", 0.0))),
        "--target_preset", str(cfg.get("target_preset", "attn_ffn")),
        "--lr", str(float(cfg.get("lr", 5e-5))),
        "--weight_decay", str(float(cfg.get("weight_decay", 1e-4))),
        "--max_steps", str(int(cfg.get("max_steps", 2000))),
        "--batch_size", str(int(cfg.get("batch_size", 1))),
        "--grad_accum", str(int(cfg.get("grad_accum", 4))),
        "--dtype", str(cfg.get("dtype", "auto")),
        "--sigma_sampling", str(cfg.get("sigma_sampling", "logit_normal")),
        "--cfg_dropout", str(float(cfg.get("cfg_dropout", 0.1))),
        "--save_every", str(int(cfg.get("save_every", 250))),
        "--log_every", str(int(cfg.get("log_every", 10))),
        "--seed", str(int(cfg.get("seed", 42))),
    ]
    alpha = int(cfg.get("alpha", 0) or 0)
    if alpha > 0:
        cmd += ["--alpha", str(alpha)]
    if cache_dir:
        cmd += ["--cache_dir", str(cache_dir)]
    if cfg.get("rebuild_cache"):
        cmd += ["--rebuild_cache"]
    if cfg.get("no_gradient_checkpointing"):
        cmd += ["--no_gradient_checkpointing"]
    if cfg.get("default_prompt"):
        cmd += ["--default_prompt", str(cfg["default_prompt"])]
    if cfg.get("resume_adapter"):
        resume = expand_path(cfg["resume_adapter"])
        if not resume.is_dir():
            raise RuntimeError(f"Resume adapter folder not found: {resume}")
        cmd += ["--resume_adapter", str(resume)]

    sample_every = int(cfg.get("sample_every", 0) or 0)
    if sample_every > 0:
        prompts = [ln.strip() for ln in str(cfg.get("sample_prompts", "")).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not prompts:
            prompts = dataset_sample_prompts(str(data_dir))
        if not prompts:
            prompts = ["A detailed close-up portrait of an Indian woman with natural skin texture, soft window light, 85mm lens."]
        prompt_file = output_dir / "sample_prompts.txt"
        prompt_file.write_text("\n".join(prompts) + "\n", encoding="utf-8")
        cmd += [
            "--sample_every", str(sample_every),
            "--sample_prompts_file", str(prompt_file),
            "--sample_dir", str(sample_dir),
            "--sample_steps", str(int(cfg.get("sample_steps", 20))),
            "--sample_guidance", str(float(cfg.get("sample_guidance", 7.5))),
            "--sample_seed", str(int(cfg.get("sample_seed", 42))),
        ]
        if cfg.get("sample_cfg_free"):
            cmd += ["--sample_cfg_free"]

    return jobs.start("train", cfg.get("run_name", "train"), cmd, REPO_ROOT, expand_path(log_dir))


def start_merge(cfg: dict, jobs: JobManager, log_dir: str) -> Job:
    if jobs.active() is not None:
        raise RuntimeError(f"Another job is already running: {jobs.job.kind} / {jobs.job.name}")
    checkpoint = expand_path(cfg["checkpoint"])
    ok, note = _check_checkpoint(checkpoint)
    if not ok:
        raise RuntimeError(f"Merge checkpoint invalid: {checkpoint} ({note})")
    adapter = expand_path(cfg["adapter"])
    if not (adapter / "adapter_config.json").is_file():
        raise RuntimeError(f"Adapter folder not found or missing adapter_config.json: {adapter}")
    repo = expand_path(cfg["dreamlite_repo"])
    if not (repo / "dreamlite2").is_dir():
        raise RuntimeError(f"DreamLite2 repo not found: {repo}")
    output = expand_path(cfg["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _base_python(), str(MERGE_SCRIPT),
        "--checkpoint", str(checkpoint),
        "--adapter", str(adapter),
        "--output", str(output),
        "--dreamlite2_repo", str(repo),
        "--scale", str(float(cfg.get("scale", 1.0))),
        "--dtype", str(cfg.get("dtype", "bf16")),
        "--mode", str(cfg.get("mode", "bundle")),
    ]
    if cfg.get("overwrite"):
        cmd += ["--overwrite"]
    return jobs.start("merge", cfg.get("name", "merge"), cmd, REPO_ROOT, expand_path(log_dir))


def start_export(cfg: dict, jobs: JobManager, log_dir: str) -> Job:
    if jobs.active() is not None:
        raise RuntimeError(f"Another job is already running: {jobs.job.kind} / {jobs.job.name}")
    merged = expand_path(cfg["merged_bundle"])
    ref = expand_path(cfg["reference_bundle"])
    if not merged.exists():
        raise RuntimeError(f"Merged bundle not found: {merged}")
    if not ref.is_dir():
        raise RuntimeError(f"Reference mobile bundle not found: {ref}")
    output = expand_path(cfg["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir = expand_path(cfg["work_dir"]) if cfg.get("work_dir") else output.parent / (output.stem + "_work")
    cmd = [
        _base_python(), str(EXPORT_SCRIPT),
        "--merged_bundle", str(merged),
        "--reference_bundle", str(ref),
        "--output", str(output),
        "--work_dir", str(work_dir),
        "--block", str(int(cfg.get("block", 32))),
        "--min_cos", str(float(cfg.get("min_cos", 0.995))),
    ]
    base_bundle = str(cfg.get("base_bundle", "")).strip()
    if base_bundle:
        cmd += ["--base_bundle", str(expand_path(base_bundle))]
    if cfg.get("strict"):
        cmd += ["--strict"]
    if cfg.get("keep_work"):
        cmd += ["--keep_work"]
    if cfg.get("dry_run"):
        cmd += ["--dry_run"]
    return jobs.start("export", cfg.get("name", "android-export"), cmd, REPO_ROOT, expand_path(log_dir))
