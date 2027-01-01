#!/usr/bin/env python3
"""Patch a merged DreamLite2-mobile transformer into an Android DLPK bundle.

The Android bundle ships a quantized split ONNX transformer (MatMulNBits nodes).
LoRA training changes only transformer Linear weights, so we map every
MatMulNBits node back to its state-dict key, re-quantize the merged weights with
the same 8-bit asymmetric block-32 layout, rewrite the ONNX graph, and repack a
new DLPK .bin with updated SHA-256 hashes.

Example:
  python training/export_android_dlpk.py \
    --merged_bundle /content/drive/MyDrive/DreamLite2-Training/merged/mobile-lora \
    --reference_bundle /content/DreamLite2/models/DreamLite2-mobile \
    --base_bundle /content/android/DreamLite2-android-model-v1.bin \
    --output /content/drive/MyDrive/DreamLite2-Training/android/mobile-lora.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path

WEIGHT_FILE = "diffusion_pytorch_model.safetensors"
DEFAULT_ANDROID_REPO = "Tommyksjw82/DreamLite2-mobile-android-onnx"
DEFAULT_ANDROID_FILE = "DreamLite2-android-model-v1.bin"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def find_safetensors(path: Path) -> Path:
    path = path.expanduser()
    if path.is_file() and path.suffix == ".safetensors":
        return path
    for cand in [path / "transformer" / WEIGHT_FILE, path / WEIGHT_FILE]:
        if cand.is_file():
            return cand
    matches = list(path.glob("*.safetensors")) if path.is_dir() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not find {WEIGHT_FILE} under {path}")


def read_dlpk(path: Path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"DLPK":
            raise ValueError(f"Not a DLPK file: {path}")
        hlen = struct.unpack("<I", f.read(4))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen


def extract_dlpk(path: Path, out_dir: Path):
    header, offset = read_dlpk(path)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "rb") as f:
        off = offset
        for entry in header["files"]:
            name = entry["name"]
            dst = out_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            f.seek(off)
            left = entry["size"]
            with open(dst, "wb") as g:
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        raise IOError(f"Short read extracting {name}")
                    g.write(chunk)
                    left -= len(chunk)
            if dst.stat().st_size != entry["size"]:
                raise IOError(f"Size mismatch extracting {name}")
            off += entry["size"]
    return header


def block_prefix(i: int) -> str:
    if i < 2:
        return f"full_attention_blocks_before.{i}"
    if i < 18:
        return f"transformer_blocks.{i - 2}"
    return f"full_attention_blocks_after.{i - 18}"


def key_from_bias(bias_name: str, ref_sd) -> str | None:
    if not bias_name or not bias_name.endswith(".bias"):
        return None
    if bias_name.startswith("cp."):
        key = "caption_projection." + bias_name[3:].replace(".bias", ".weight")
        return key if key in ref_sd else None
    m = re.match(r"bl\.(\d+)\.b\.(.+)\.bias$", bias_name)
    if m:
        key = f"{block_prefix(int(m.group(1)))}.{m.group(2)}.weight"
        return key if key in ref_sd else None
    direct = bias_name[:-5] + ".weight"
    if direct in ref_sd:
        return direct
    return None


def dequant_node(node, inits):
    import numpy as np
    from onnx import TensorProto

    def get_arr(name):
        t = inits[name]
        dt = {
            TensorProto.FLOAT: np.float32,
            TensorProto.FLOAT16: np.float16,
            TensorProto.UINT8: np.uint8,
            TensorProto.INT8: np.int8,
        }.get(t.data_type)
        if dt is None:
            raise TypeError(f"Unsupported quant tensor dtype {t.data_type} for {name}")
        return np.frombuffer(t.raw_data, dtype=dt).reshape(list(t.dims))

    b = get_arr(node.input[1]).astype(np.float32)
    s = get_arr(node.input[2]).astype(np.float32)
    z = get_arr(node.input[3]).astype(np.float32)
    w = (b - z[:, :, None]) * s[:, :, None]
    return w.reshape(w.shape[0], -1)


def quant_asym(w, block: int = 32):
    import numpy as np

    w = w.astype(np.float32)
    n, k = w.shape
    if k % block != 0:
        raise ValueError(f"Weight shape {w.shape} not divisible by block {block}")
    wb = w.reshape(n, k // block, block)
    mn = wb.min(axis=2)
    mx = wb.max(axis=2)
    scale = (mx - mn) / 255.0
    scale = np.where(scale < 1e-12, 1e-8, scale).astype(np.float32)
    zp = np.clip(np.round(-mn / scale), 0, 255).astype(np.uint8)
    q = np.clip(np.round(wb / scale[:, :, None]) + zp[:, :, None].astype(np.float32), 0, 255).astype(np.uint8)
    return q, scale, zp


def download_base_bundle(dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(
        repo_id=DEFAULT_ANDROID_REPO,
        filename=DEFAULT_ANDROID_FILE,
        local_dir=str(dest_dir),
    )
    return Path(p)


def main():
    ap = argparse.ArgumentParser(description="Convert merged DreamLite2-mobile safetensors to Android DLPK")
    ap.add_argument("--merged_bundle", required=True, help="Merged mobile bundle dir, transformer dir, or safetensors file")
    ap.add_argument("--reference_bundle", required=True, help="Original DreamLite2-mobile bundle dir for weight matching")
    ap.add_argument("--base_bundle", default=None, help="Original Android DLPK .bin; downloads if missing")
    ap.add_argument("--output", required=True, help="Output Android DLPK .bin path")
    ap.add_argument("--work_dir", default=None, help="Working directory (default: output parent / work)")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--min_cos", type=float, default=0.995)
    ap.add_argument("--strict", action="store_true", help="Fail if any changed transformer key was not found in ONNX")
    ap.add_argument("--keep_work", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from safetensors.torch import load_file

    merged_path = find_safetensors(Path(args.merged_bundle))
    ref_path = find_safetensors(Path(args.reference_bundle))
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else out_path.parent / (out_path.stem + "_work")
    extracted = work_dir / "extracted"
    patched_dir = work_dir / "patched"
    work_dir.mkdir(parents=True, exist_ok=True)
    patched_dir.mkdir(parents=True, exist_ok=True)

    base_bundle = Path(args.base_bundle).expanduser() if args.base_bundle else None
    if base_bundle is None or not base_bundle.is_file():
        print("Downloading original Android DLPK bundle...", flush=True)
        base_bundle = download_base_bundle(work_dir / "android_base")
    print(f"Android base DLPK: {base_bundle}", flush=True)

    print("Loading reference and merged transformer weights...", flush=True)
    ref_sd = load_file(str(ref_path), device="cpu")
    merged_sd = load_file(str(merged_path), device="cpu")
    changed_keys = set()
    for k, v in merged_sd.items():
        if k in ref_sd and not (v.shape == ref_sd[k].shape and bool((v == ref_sd[k]).all())):
            changed_keys.add(k)
    print(f"Changed transformer keys: {len(changed_keys)}", flush=True)
    if not changed_keys:
        print("No changed weights; aborting.", flush=True)
        return

    shapes = {}
    for k, v in ref_sd.items():
        if v.ndim == 2 and v.shape[0] >= 128 and v.shape[1] >= 128:
            shapes.setdefault(tuple(v.shape), []).append(k)
    print(f"Reference candidate 2D weights: {sum(len(v) for v in shapes.values())}", flush=True)

    header = extract_dlpk(base_bundle, extracted)
    print(f"Extracted {len(header['files'])} DLPK files to {extracted}", flush=True)

    mapping = {}
    used_keys = set()
    patched_keys = set()
    patched_nodes = 0
    mapped_nodes = 0
    updated_files = set()
    onnx_files = sorted(p for p in extracted.iterdir() if p.suffix == ".onnx")
    print("ONNX files:", [p.name for p in onnx_files], flush=True)

    for onnx_path in onnx_files:
        model = onnx.load(str(onnx_path), load_external_data=True)
        inits = {i.name: i for i in model.graph.initializer}
        cons = {}
        for n in model.graph.node:
            for inp in n.input:
                cons.setdefault(inp, []).append(n)
        mm_nodes = [n for n in model.graph.node if n.op_type == "MatMulNBits"]
        if not mm_nodes:
            print(f"  {onnx_path.name}: no MatMulNBits nodes; leaving untouched", flush=True)
            continue
        print(f"  {onnx_path.name}: {len(mm_nodes)} MatMulNBits nodes", flush=True)
        file_changed = False
        for idx, node in enumerate(mm_nodes):
            w = dequant_node(node, inits)
            bias_name = None
            for c in cons.get(node.output[0], []):
                if c.op_type == "Add":
                    for inp in c.input:
                        if inp in inits and inp.endswith(".bias"):
                            bias_name = inp
                            break
                if bias_name:
                    break
            key = None
            cos_val = None
            if bias_name:
                candidate = key_from_bias(bias_name, ref_sd)
                if candidate and tuple(ref_sd[candidate].shape) == w.shape:
                    ref_w = ref_sd[candidate].float().numpy()
                    cos = float((w * ref_w).sum() / ((np.linalg.norm(w) * np.linalg.norm(ref_w)) + 1e-9))
                    if cos >= args.min_cos:
                        key = candidate
                        cos_val = cos
            if key is None:
                best = (None, -1.0)
                for k in shapes.get(w.shape, []):
                    if k in used_keys and k not in changed_keys:
                        continue
                    ref_w = ref_sd[k].float().numpy()
                    cos = float((w * ref_w).sum() / ((np.linalg.norm(w) * np.linalg.norm(ref_w)) + 1e-9))
                    if cos > best[1]:
                        best = (k, cos)
                if best[0] is not None and best[1] >= args.min_cos:
                    key = best[0]
                    cos_val = best[1]
            if key is None:
                print(f"    unmatched node {node.name} shape={w.shape} bias={bias_name}", flush=True)
                continue
            mapping[f"{onnx_path.name}:{node.name}"] = {
                "key": key, "shape": list(w.shape), "cos": round(float(cos_val), 6), "bias": bias_name,
            }
            used_keys.add(key)
            mapped_nodes += 1
            if key not in changed_keys:
                continue
            merged_w = merged_sd[key].float().numpy()
            if merged_w.shape != w.shape:
                if merged_w.T.shape == w.shape:
                    merged_w = merged_w.T
                else:
                    raise ValueError(f"Shape mismatch for {key}: merged {merged_w.shape} vs onnx {w.shape}")
            block_size = args.block
            for attr in node.attribute:
                if attr.name == "block_size":
                    block_size = int(onnx.helper.get_attribute_value(attr))
            q, s, z = quant_asym(merged_w, block_size)
            new_inits = [
                numpy_helper.from_array(q.reshape(list(q.shape[0:1]) + [q.shape[1], q.shape[2]]), name=node.input[1]),
                numpy_helper.from_array(s, name=node.input[2]),
                numpy_helper.from_array(z, name=node.input[3]),
            ]
            for new in new_inits:
                inits[new.name].CopyFrom(new)
            patched_nodes += 1
            patched_keys.add(key)
            file_changed = True
            if patched_nodes <= 3 or patched_nodes % 50 == 0:
                rec = ((q.astype(np.float32) - z[:, :, None]) * s[:, :, None]).reshape(w.shape[0], -1)
                err = float(np.abs(merged_w - rec).mean())
                print(f"    patched {patched_nodes}: {key} cos={cos_val:.5f} qerr={err:.5f}", flush=True)
        if file_changed and not args.dry_run:
            # Preserve the original external data file name when the graph uses one.
            ext_location = None
            for init in model.graph.initializer:
                if init.data_location == onnx.TensorProto.EXTERNAL:
                    for entry in init.external_data:
                        if entry.key == "location":
                            ext_location = entry.value
                            break
                if ext_location:
                    break
            dest_onnx = patched_dir / onnx_path.name
            if dest_onnx.exists():
                dest_onnx.unlink()
            old_data_name = ext_location or f"{onnx_path.name}.data"
            old_data = patched_dir / old_data_name
            if old_data.exists():
                old_data.unlink()
            onnx.save_model(
                model, str(dest_onnx), save_as_external_data=True,
                all_tensors_to_one_file=True, location=old_data_name,
                size_threshold=1024, convert_attribute=False,
            )
            updated_files.add(onnx_path.name)
            if (patched_dir / old_data_name).exists():
                updated_files.add(old_data_name)
            print(f"  saved patched {onnx_path.name} ({dest_onnx.stat().st_size} bytes)", flush=True)
        del model, inits, cons

    missing_changed = sorted(changed_keys - patched_keys)
    print(f"Mapped nodes: {mapped_nodes}; patched nodes: {patched_nodes}; patched unique keys: {len(patched_keys)}/{len(changed_keys)}", flush=True)
    if missing_changed:
        print(f"WARNING: {len(missing_changed)} changed keys not present in ONNX, e.g. {missing_changed[:8]}", flush=True)
        if args.strict:
            raise SystemExit(2)
    if patched_nodes == 0:
        raise SystemExit("No MatMulNBits nodes were patched; check the merged bundle and base DLPK.")

    (work_dir / "mapping.json").write_text(json.dumps({
        "merged": str(merged_path), "reference": str(ref_path), "base_bundle": str(base_bundle),
        "changed_keys": sorted(changed_keys), "patched_keys": sorted(patched_keys),
        "missing_changed": missing_changed, "mapping": mapping,
    }, indent=1), encoding="utf-8")
    if args.dry_run:
        print("Dry run complete; no DLPK written.", flush=True)
        return

    # Repack DLPK preserving original file order; add new external-data entries if needed.
    new_files = []
    seen = set()
    for entry in header["files"]:
        name = entry["name"]
        seen.add(name)
        if name in updated_files:
            p = patched_dir / name
        else:
            p = extracted / name
        if not p.exists():
            # Old external data file was replaced by a differently named one.
            alt = patched_dir / name
            if alt.exists():
                p = alt
            else:
                raise FileNotFoundError(f"Missing file for DLPK repack: {name}")
        new_files.append({"name": name, "size": p.stat().st_size, "sha256": sha_file(p), "_path": p})
    for name in sorted(updated_files):
        if name not in seen:
            p = patched_dir / name
            new_files.append({"name": name, "size": p.stat().st_size, "sha256": sha_file(p), "_path": p})
    new_header = {"version": header.get("version", 1), "files": [
        {"name": x["name"], "size": x["size"], "sha256": x["sha256"]} for x in new_files
    ]}
    hbytes = json.dumps(new_header).encode("utf-8")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"DLPK")
        f.write(struct.pack("<I", len(hbytes)))
        f.write(hbytes)
        for x in new_files:
            with open(x["_path"], "rb") as src:
                shutil.copyfileobj(src, f, length=1 << 20)
    os.replace(tmp, out_path)
    # Verify all hashes and full length.
    with open(out_path, "rb") as f:
        assert f.read(4) == b"DLPK"
        hl = struct.unpack("<I", f.read(4))[0]
        hj = json.loads(f.read(hl).decode("utf-8"))
        off = 8 + hl
        for x in hj["files"]:
            f.seek(off)
            h = hashlib.sha256()
            left = x["size"]
            while left > 0:
                b = f.read(min(1 << 20, left))
                if not b:
                    raise IOError("short read during verification")
                h.update(b)
                left -= len(b)
            if h.hexdigest() != x["sha256"]:
                raise IOError(f"hash mismatch in output for {x['name']}")
            off += x["size"]
        if off != out_path.stat().st_size:
            raise IOError("DLPK size mismatch after repack")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, sha256={sha_file(out_path)})", flush=True)
    if not args.keep_work:
        shutil.rmtree(extracted, ignore_errors=True)
    print(f"DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
