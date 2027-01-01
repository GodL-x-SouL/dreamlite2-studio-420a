#!/usr/bin/env python3
"""DreamLite2 Studio — Gradio training / merge / Android export / inference WebUI."""

from __future__ import annotations

import html
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gradio as gr  # noqa: E402

import backend  # noqa: E402
import inference  # noqa: E402
import zen_theme  # noqa: E402

DEFAULTS = backend.default_paths()
JOBS = backend.JobManager()
INF = inference.InferenceManager()
GRADIO_MAJOR = int(str(getattr(gr, "__version__", "5")).split(".")[0])


def err_html(msg: str) -> str:
    return f'<div class="zen-banner"><span class="zen-pill danger">error</span> {html.escape(str(msg))}</div>'


def _train_refresh(output_dir: str, sample_dir: str):
    status = JOBS.status_html("train")
    log = backend.current_log(JOBS, "train")
    metrics = backend.read_metrics(output_dir)
    chart = backend.loss_chart_html(metrics)
    samples, info = backend.latest_samples(sample_dir, output_dir)
    return status, log, chart, samples, info


def _merge_refresh():
    return JOBS.status_html("merge"), backend.current_log(JOBS, "merge")


def _export_refresh():
    return JOBS.status_html("export"), backend.current_log(JOBS, "export")


def cb_apply_root(root: str):
    vals = backend.apply_root_to_paths(root or DEFAULTS["root"])
    return vals[:10]


def cb_prepare_workspace(root, dataset, adapter, cache, sample, mb, mm, android, base_bundle, infer_dir, logs):
    try:
        paths = {
            "root": root, "dataset_dir": dataset, "adapter_dir": adapter, "cache_dir": cache,
            "sample_dir": sample, "merged_base_dir": mb, "merged_mobile_dir": mm,
            "android_dir": android, "android_base_bundle": base_bundle,
            "inference_dir": infer_dir, "logs_dir": logs,
        }
        return backend.prepare_directories(paths)
    except Exception as e:
        return err_html(e)


def cb_validate_workspace(root, repo, base_ckpt, mobile_ckpt, dataset, adapter, cache, sample, mb, mm, android, base_bundle, infer_dir, logs):
    paths = {
        "root": root, "dreamlite_repo": repo, "base_checkpoint": base_ckpt,
        "mobile_checkpoint": mobile_ckpt, "dataset_dir": dataset, "adapter_dir": adapter,
        "cache_dir": cache, "sample_dir": sample, "merged_base_dir": mb,
        "merged_mobile_dir": mm, "android_dir": android, "android_base_bundle": base_bundle,
        "inference_dir": infer_dir, "logs_dir": logs,
    }
    try:
        return backend.validate_paths(paths)
    except Exception as e:
        return err_html(e)


def cb_mount_drive():
    return html.escape(backend.mount_drive())


def cb_inspect_dataset(dataset: str, mode: str):
    try:
        summary, gallery, _ = backend.inspect_dataset(dataset, mode)
        return summary, gallery
    except Exception as e:
        return f"Error inspecting dataset: {e}", []


def cb_start_training(
    checkpoint, mode, dataset_dir, output_dir, cache_dir, sample_dir, default_prompt,
    resolution, rank, alpha, dropout, target_preset, lr, weight_decay, max_steps,
    batch_size, grad_accum, dtype, sigma_sampling, cfg_dropout, save_every, log_every, seed,
    resume_adapter, rebuild_cache, no_grad_ckpt,
    sample_every, sample_steps, sample_guidance, sample_seed, sample_cfg_free, sample_prompts,
    dreamlite_repo,
):
    try:
        INF.unload()
        cfg = {
            "checkpoint": checkpoint, "mode": mode, "data_dir": dataset_dir,
            "output_dir": output_dir, "cache_dir": cache_dir, "sample_dir": sample_dir,
            "default_prompt": default_prompt, "resolution": resolution, "rank": rank,
            "alpha": alpha, "dropout": dropout, "target_preset": target_preset,
            "lr": lr, "weight_decay": weight_decay, "max_steps": max_steps,
            "batch_size": batch_size, "grad_accum": grad_accum, "dtype": dtype,
            "sigma_sampling": sigma_sampling, "cfg_dropout": cfg_dropout,
            "save_every": save_every, "log_every": log_every, "seed": seed,
            "resume_adapter": resume_adapter, "rebuild_cache": rebuild_cache,
            "no_gradient_checkpointing": no_grad_ckpt, "sample_every": sample_every,
            "sample_steps": sample_steps, "sample_guidance": sample_guidance,
            "sample_seed": sample_seed, "sample_cfg_free": sample_cfg_free,
            "sample_prompts": sample_prompts, "dreamlite_repo": dreamlite_repo,
            "run_name": Path(output_dir).name or "train",
        }
        log_dir = str(backend.expand_path(output_dir) / "logs")
        job = backend.start_training(cfg, JOBS, log_dir)
        status = JOBS.status_html("train")
        log = backend.current_log(JOBS, "train")
        metrics = backend.read_metrics(output_dir)
        chart = backend.loss_chart_html(metrics)
        samples, info = backend.latest_samples(sample_dir, output_dir)
        return status, log, chart, samples, info
    except Exception as e:
        return err_html(e), "", backend.loss_chart_html([]), [], ""


def cb_stop_train(output_dir, sample_dir):
    msg = JOBS.stop()
    status, log, chart, samples, info = _train_refresh(output_dir, sample_dir)
    return f'<div class="zen-banner"><span class="zen-pill warn">stop</span> {html.escape(msg)}</div>' + status, log, chart, samples, info


def cb_refresh_train(output_dir, sample_dir):
    return _train_refresh(output_dir, sample_dir)


def cb_start_merge(checkpoint, adapter, output, scale, dtype, mode, overwrite, dreamlite_repo):
    try:
        INF.unload()
        cfg = {
            "checkpoint": checkpoint, "adapter": adapter, "output": output,
            "scale": scale, "dtype": dtype, "mode": mode, "overwrite": overwrite,
            "dreamlite_repo": dreamlite_repo, "name": Path(output).name or "merge",
        }
        log_dir = str(backend.expand_path(output).parent / "logs")
        backend.start_merge(cfg, JOBS, log_dir)
        return _merge_refresh()
    except Exception as e:
        return err_html(e), ""


def cb_stop_merge():
    msg = JOBS.stop()
    status, log = _merge_refresh()
    return f'<div class="zen-banner"><span class="zen-pill warn">stop</span> {html.escape(msg)}</div>' + status, log


def cb_start_export(merged, reference, base_bundle, output, work_dir, block, min_cos, strict, keep_work, dry_run):
    try:
        INF.unload()
        cfg = {
            "merged_bundle": merged, "reference_bundle": reference, "base_bundle": base_bundle,
            "output": output, "work_dir": work_dir, "block": block, "min_cos": min_cos,
            "strict": strict, "keep_work": keep_work, "dry_run": dry_run,
            "name": Path(output).name or "android-export",
        }
        log_dir = str(backend.expand_path(output).parent / "logs")
        backend.start_export(cfg, JOBS, log_dir)
        return _export_refresh()
    except Exception as e:
        return err_html(e), ""


def cb_stop_export():
    msg = JOBS.stop()
    status, log = _export_refresh()
    return f'<div class="zen-banner"><span class="zen-pill warn">stop</span> {html.escape(msg)}</div>' + status, log


def cb_generate(
    model_path, pipeline_kind, adapter_path, scale, merged_cache_dir, dreamlite_repo, dtype,
    prompt, negative_prompt, width, height, steps, guidance, text_guidance, image_guidance,
    seed, count, output_dir, reference_image,
):
    if JOBS.active() is not None:
        msg = f"Another job is running ({JOBS.active().kind} / {JOBS.active().name}). Wait for it to finish or stop it before inference."
        return f"<div class='zen-banner'><span class='zen-pill danger'>busy</span> {html.escape(msg)}</div>", [], backend.list_inference_outputs(output_dir)
    try:
        saved, info = INF.generate(
            model_path=model_path, adapter_path=adapter_path, scale=float(scale),
            pipeline_kind=pipeline_kind, dreamlite_repo=dreamlite_repo,
            merged_cache_dir=merged_cache_dir, dtype=dtype, prompt=prompt,
            negative_prompt=negative_prompt or "", width=int(width), height=int(height),
            steps=int(steps), guidance=float(guidance), text_guidance=float(text_guidance),
            image_guidance=float(image_guidance), seed=int(seed), count=int(count),
            output_dir=output_dir, reference_image=reference_image,
        )
        status = f'<div class="zen-banner"><span class="zen-pill ok">generated</span> {html.escape(info).replace(chr(10), "<br>")}</div>'
        gallery = [(p, os.path.basename(p)) for p in saved]
        return status, gallery, backend.list_inference_outputs(output_dir)
    except Exception as e:
        return err_html(e), [], backend.list_inference_outputs(output_dir)


def cb_unload_inference():
    try:
        return f'<div class="zen-banner"><span class="zen-pill ok">unloaded</span> {html.escape(INF.unload_status())}</div>'
    except Exception as e:
        return err_html(e)


def cb_refresh_inference(output_dir):
    return backend.list_inference_outputs(output_dir)


def cb_runtime_banner():
    return backend.runtime_banner(JOBS, backend.drive_mounted())


def build_ui() -> gr.Blocks:
    css = zen_theme.build_css()
    base_theme = gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    )
    blocks_kwargs = {"title": "DreamLite2 Studio"}
    if GRADIO_MAJOR < 6:
        blocks_kwargs.update(css=css, theme=base_theme, js=zen_theme.THEME_JS)
    with gr.Blocks(**blocks_kwargs) as demo:
        if GRADIO_MAJOR >= 6:
            demo._studio_launch_kwargs = {"theme": base_theme, "css": css, "js": zen_theme.THEME_JS}
        gr.HTML(zen_theme.HEADER_HTML)
        banner = gr.HTML(backend.runtime_banner(JOBS, backend.drive_mounted()))

        with gr.Tabs():
            # ------------------------------------------------------------------ Workspace
            with gr.Tab("Workspace"):
                gr.Markdown(
                    "### Workspace & Google Drive paths\n"
                    "Point every field at your mounted Google Drive. The **Create folders** button makes the "
                    "required directories first, then you can edit any path before training starts."
                )
                with gr.Row():
                    ws_root = gr.Textbox(label="GDrive workspace root", value=DEFAULTS["root"], scale=3, elem_classes=["zen-mono"])
                    ws_apply = gr.Button("Apply root to subpaths", variant="secondary", scale=1)
                    ws_prepare = gr.Button("Create folders", variant="primary", scale=1)
                    ws_validate = gr.Button("Validate paths", variant="secondary", scale=1)
                    ws_mount = gr.Button("Mount Google Drive", variant="secondary", scale=1)
                ws_status = gr.HTML()
                ws_drive = gr.Markdown()
                with gr.Row():
                    ws_repo = gr.Textbox(label="DreamLite2 repo (contains dreamlite2/)", value=DEFAULTS["dreamlite_repo"], elem_classes=["zen-mono"])
                    ws_base_ckpt = gr.Textbox(label="Base checkpoint bundle", value=DEFAULTS["base_checkpoint"], elem_classes=["zen-mono"])
                    ws_mobile_ckpt = gr.Textbox(label="Mobile checkpoint bundle", value=DEFAULTS["mobile_checkpoint"], elem_classes=["zen-mono"])
                with gr.Row():
                    ws_dataset = gr.Textbox(label="Dataset directory", value=DEFAULTS["dataset_dir"], elem_classes=["zen-mono"])
                    ws_adapter = gr.Textbox(label="Adapter output directory", value=DEFAULTS["adapter_dir"], elem_classes=["zen-mono"])
                    ws_cache = gr.Textbox(label="Cache directory", value=DEFAULTS["cache_dir"], elem_classes=["zen-mono"])
                with gr.Row():
                    ws_sample = gr.Textbox(label="Training preview samples directory", value=DEFAULTS["sample_dir"], elem_classes=["zen-mono"])
                    ws_merged_base = gr.Textbox(label="Merged base output directory", value=DEFAULTS["merged_base_dir"], elem_classes=["zen-mono"])
                    ws_merged_mobile = gr.Textbox(label="Merged mobile output directory", value=DEFAULTS["merged_mobile_dir"], elem_classes=["zen-mono"])
                with gr.Row():
                    ws_android = gr.Textbox(label="Android output directory", value=DEFAULTS["android_dir"], elem_classes=["zen-mono"])
                    ws_android_base = gr.Textbox(label="Original Android DLPK bundle (auto-download if missing)", value=DEFAULTS["android_base_bundle"], elem_classes=["zen-mono"])
                    ws_infer = gr.Textbox(label="Inference output directory", value=DEFAULTS["inference_dir"], elem_classes=["zen-mono"])
                ws_logs = gr.Textbox(label="Job logs directory", value=DEFAULTS["logs_dir"], elem_classes=["zen-mono"])

                ws_apply.click(
                    cb_apply_root, inputs=[ws_root],
                    outputs=[ws_dataset, ws_adapter, ws_cache, ws_sample, ws_merged_base, ws_merged_mobile, ws_android, ws_android_base, ws_infer, ws_logs],
                )
                ws_prepare.click(
                    cb_prepare_workspace,
                    inputs=[ws_root, ws_dataset, ws_adapter, ws_cache, ws_sample, ws_merged_base, ws_merged_mobile, ws_android, ws_android_base, ws_infer, ws_logs],
                    outputs=[ws_status],
                )
                ws_validate.click(
                    cb_validate_workspace,
                    inputs=[ws_root, ws_repo, ws_base_ckpt, ws_mobile_ckpt, ws_dataset, ws_adapter, ws_cache, ws_sample, ws_merged_base, ws_merged_mobile, ws_android, ws_android_base, ws_infer, ws_logs],
                    outputs=[ws_status],
                )
                ws_mount.click(cb_mount_drive, outputs=[ws_drive])

                gr.Markdown("### Dataset preview")
                with gr.Row():
                    ws_ds_mode = gr.Dropdown(label="Dataset mode", choices=["generate", "edit"], value="generate", scale=1)
                    ws_ds_refresh = gr.Button("Inspect dataset", variant="secondary", scale=1)
                ws_ds_summary = gr.Markdown("Click **Inspect dataset** to validate `metadata.jsonl` / sidecars and preview images.")
                ws_ds_gallery = gr.Gallery(label="Dataset preview (first 16 samples)", columns=4, height=340)
                ws_ds_refresh.click(cb_inspect_dataset, inputs=[ws_dataset, ws_ds_mode], outputs=[ws_ds_summary, ws_ds_gallery])

            # ------------------------------------------------------------------ Train
            with gr.Tab("Train"):
                with gr.Row():
                    with gr.Column(scale=5, elem_classes=["zen-card"]):
                        gr.HTML('<div class="zen-eyebrow">LoRA training</div><div class="zen-h">Train adapter</div>')
                        tr_ckpt = gr.Textbox(label="Training checkpoint (base 20-step or mobile 4-step bundle)", value=DEFAULTS["base_checkpoint"], elem_classes=["zen-mono"])
                        tr_repo = gr.Textbox(label="DreamLite2 repo", value=DEFAULTS["dreamlite_repo"], elem_classes=["zen-mono"])
                        with gr.Row():
                            tr_mode = gr.Dropdown(label="Mode", choices=["generate", "edit"], value="generate")
                            tr_target = gr.Dropdown(label="LoRA target preset", choices=["attn_ffn", "attn", "all_linear"], value="attn_ffn")
                            tr_dtype = gr.Dropdown(label="dtype", choices=["auto", "fp16", "bf16", "fp32"], value="auto")
                        with gr.Row():
                            tr_dataset = gr.Textbox(label="Dataset directory", value=DEFAULTS["dataset_dir"], elem_classes=["zen-mono"])
                            tr_output = gr.Textbox(label="Adapter output directory", value=DEFAULTS["adapter_dir"], elem_classes=["zen-mono"])
                        with gr.Row():
                            tr_cache = gr.Textbox(label="Cache directory (latents + prompt embeds)", value=DEFAULTS["cache_dir"], elem_classes=["zen-mono"])
                            tr_sample_dir = gr.Textbox(label="Training preview samples directory", value=DEFAULTS["sample_dir"], elem_classes=["zen-mono"])
                        with gr.Row():
                            tr_res = gr.Number(label="Resolution", value=1024, precision=0)
                            tr_rank = gr.Number(label="Rank", value=16, precision=0)
                            tr_alpha = gr.Number(label="Alpha (0 = rank)", value=0, precision=0)
                            tr_dropout = gr.Number(label="LoRA dropout", value=0.0)
                        with gr.Row():
                            tr_lr = gr.Number(label="Learning rate", value=5e-5)
                            tr_wd = gr.Number(label="Weight decay", value=1e-4)
                            tr_steps = gr.Number(label="Max optimizer steps", value=2000, precision=0)
                            tr_save_every = gr.Number(label="Save every", value=250, precision=0)
                        with gr.Row():
                            tr_batch = gr.Number(label="Batch size", value=1, precision=0)
                            tr_accum = gr.Number(label="Grad accumulation", value=4, precision=0)
                            tr_log_every = gr.Number(label="Log every", value=10, precision=0)
                            tr_seed = gr.Number(label="Seed", value=42, precision=0)
                        with gr.Row():
                            tr_sigma = gr.Dropdown(label="Sigma sampling", choices=["logit_normal", "uniform"], value="logit_normal")
                            tr_cfg_drop = gr.Number(label="CFG / caption dropout", value=0.1)
                            tr_resume = gr.Textbox(label="Resume adapter (optional)", value="", elem_classes=["zen-mono"])
                        with gr.Row():
                            tr_rebuild = gr.Checkbox(label="Rebuild cache", value=False)
                            tr_no_gc = gr.Checkbox(label="Disable gradient checkpointing", value=False)
                        tr_default_prompt = gr.Textbox(label="Default caption (only if sidecar captions are missing)", value="", elem_classes=["zen-mono"])
                        with gr.Accordion("Training preview samples", open=True):
                            gr.Markdown(
                                "Samples are generated from the live training adapter at each `sample every` interval "
                                "(and at the final step), saved under `sample dir/step-XXXXXX/`. Prompts are encoded once before training."
                            )
                            with gr.Row():
                                tr_sample_every = gr.Number(label="Sample every steps (0 = off)", value=250, precision=0)
                                tr_sample_steps = gr.Number(label="Sample denoise steps (20 base / 4 mobile)", value=20, precision=0)
                                tr_sample_guidance = gr.Number(label="Sample guidance", value=7.5)
                                tr_sample_seed = gr.Number(label="Sample seed", value=42, precision=0)
                            tr_sample_cfg = gr.Checkbox(label="CFG-free sampling (enable for mobile checkpoint)", value=False)
                            tr_sample_prompts = gr.Textbox(
                                label="Preview prompts (one per line)",
                                lines=4,
                                value=(
                                    "Close-up portrait of an Indian woman with natural skin texture, clear eyes and a soft smile, window light, 85mm lens.\n"
                                    "Full-body photograph of an Indian man standing naturally, hands and feet visible, natural proportions, 35mm lens.\n"
                                    "Close-up of an Indian couple laughing together, natural teeth and eyes visible, warm light, 50mm lens."
                                ),
                            )
                        with gr.Row():
                            tr_start = gr.Button("Start training", variant="primary", scale=2)
                            tr_stop = gr.Button("Stop training", variant="secondary", scale=1)
                            tr_refresh = gr.Button("Refresh", variant="secondary", scale=1)
                    with gr.Column(scale=6):
                        tr_status = gr.HTML(JOBS.status_html("train"))
                        tr_chart = gr.HTML(backend.loss_chart_html([]))
                        tr_sample_info = gr.Markdown("No preview samples yet.")
                        tr_samples = gr.Gallery(label="Training preview samples (latest step)", columns=3, height=360)
                        tr_log = gr.Textbox(label="Training log", lines=18, interactive=False, elem_classes=["zen-log"])

                tr_start.click(
                    cb_start_training,
                    inputs=[
                        tr_ckpt, tr_mode, tr_dataset, tr_output, tr_cache, tr_sample_dir, tr_default_prompt,
                        tr_res, tr_rank, tr_alpha, tr_dropout, tr_target, tr_lr, tr_wd, tr_steps,
                        tr_batch, tr_accum, tr_dtype, tr_sigma, tr_cfg_drop, tr_save_every, tr_log_every, tr_seed,
                        tr_resume, tr_rebuild, tr_no_gc,
                        tr_sample_every, tr_sample_steps, tr_sample_guidance, tr_sample_seed, tr_sample_cfg, tr_sample_prompts,
                        tr_repo,
                    ],
                    outputs=[tr_status, tr_log, tr_chart, tr_samples, tr_sample_info],
                )
                tr_stop.click(cb_stop_train, inputs=[tr_output, tr_sample_dir], outputs=[tr_status, tr_log, tr_chart, tr_samples, tr_sample_info])
                tr_refresh.click(cb_refresh_train, inputs=[tr_output, tr_sample_dir], outputs=[tr_status, tr_log, tr_chart, tr_samples, tr_sample_info])

            # ------------------------------------------------------------------ Merge
            with gr.Tab("Merge"):
                with gr.Row():
                    with gr.Column(scale=5, elem_classes=["zen-card"]):
                        gr.HTML('<div class="zen-eyebrow">Adapter merge</div><div class="zen-h">Merge LoRA into Base or Mobile</div>')
                        gr.Markdown("Merging copies the full checkpoint bundle and replaces `transformer/diffusion_pytorch_model.safetensors` with the merged weights. Use **Mobile** output for Android export.")
                        mg_ckpt = gr.Textbox(label="Checkpoint bundle to merge into (base or mobile)", value=DEFAULTS["mobile_checkpoint"], elem_classes=["zen-mono"])
                        mg_adapter = gr.Textbox(label="Adapter directory (contains adapter_config.json)", value=DEFAULTS["adapter_dir"], elem_classes=["zen-mono"])
                        mg_output = gr.Textbox(label="Merged output directory", value=DEFAULTS["merged_mobile_dir"], elem_classes=["zen-mono"])
                        with gr.Row():
                            mg_scale = gr.Slider(label="LoRA scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            mg_dtype = gr.Dropdown(label="Output dtype", choices=["bf16", "fp16", "fp32"], value="bf16")
                            mg_mode = gr.Dropdown(label="Mode", choices=["bundle", "transformer_dir"], value="bundle")
                        mg_overwrite = gr.Checkbox(label="Overwrite existing output directory", value=True)
                        mg_repo = gr.Textbox(label="DreamLite2 repo", value=DEFAULTS["dreamlite_repo"], elem_classes=["zen-mono"])
                        with gr.Row():
                            mg_start = gr.Button("Start merge", variant="primary", scale=2)
                            mg_stop = gr.Button("Stop merge", variant="secondary", scale=1)
                            mg_refresh = gr.Button("Refresh", variant="secondary", scale=1)
                    with gr.Column(scale=6):
                        mg_status = gr.HTML(JOBS.status_html("merge"))
                        mg_log = gr.Textbox(label="Merge log", lines=22, interactive=False, elem_classes=["zen-log"])
                mg_start.click(cb_start_merge, inputs=[mg_ckpt, mg_adapter, mg_output, mg_scale, mg_dtype, mg_mode, mg_overwrite, mg_repo], outputs=[mg_status, mg_log])
                mg_stop.click(cb_stop_merge, outputs=[mg_status, mg_log])
                mg_refresh.click(_merge_refresh, outputs=[mg_status, mg_log])

            # ------------------------------------------------------------------ Android Export
            with gr.Tab("Android Export"):
                with gr.Row():
                    with gr.Column(scale=5, elem_classes=["zen-card"]):
                        gr.HTML('<div class="zen-eyebrow">ONNX / DLPK</div><div class="zen-h">Merged Mobile → Android DLPK</div>')
                        gr.Markdown(
                            "Patches the 8-bit asymmetric block-32 `MatMulNBits` weights inside the Android DLPK's split ONNX "
                            "transformer from your merged mobile safetensors, then repacks a verified `.bin` bundle. "
                            "The original Android DLPK is required as the graph template; it downloads automatically if the path is missing."
                        )
                        ex_merged = gr.Textbox(label="Merged mobile bundle / transformer / safetensors", value=DEFAULTS["merged_mobile_dir"], elem_classes=["zen-mono"])
                        ex_ref = gr.Textbox(label="Reference original mobile bundle (for weight matching)", value=DEFAULTS["mobile_checkpoint"], elem_classes=["zen-mono"])
                        ex_base = gr.Textbox(label="Original Android DLPK .bin (auto-download if missing)", value=DEFAULTS["android_base_bundle"], elem_classes=["zen-mono"])
                        ex_output = gr.Textbox(label="Output Android DLPK .bin", value=f"{DEFAULTS['android_dir']}/DreamLite2-android-lora.bin", elem_classes=["zen-mono"])
                        ex_work = gr.Textbox(label="Work directory (patched ONNX + extracted files)", value=f"{DEFAULTS['android_dir']}/work", elem_classes=["zen-mono"])
                        with gr.Row():
                            ex_block = gr.Number(label="Quant block size", value=32, precision=0)
                            ex_min_cos = gr.Number(label="Minimum mapping cosine", value=0.995)
                        with gr.Row():
                            ex_strict = gr.Checkbox(label="Strict: fail on unmapped changed keys", value=False)
                            ex_keep = gr.Checkbox(label="Keep extracted work files", value=False)
                            ex_dry = gr.Checkbox(label="Dry run (map + patch ONNX only)", value=False)
                        with gr.Row():
                            ex_start = gr.Button("Export Android DLPK", variant="primary", scale=2)
                            ex_stop = gr.Button("Stop export", variant="secondary", scale=1)
                            ex_refresh = gr.Button("Refresh", variant="secondary", scale=1)
                    with gr.Column(scale=6):
                        ex_status = gr.HTML(JOBS.status_html("export"))
                        ex_log = gr.Textbox(label="Android export log", lines=24, interactive=False, elem_classes=["zen-log"])
                ex_start.click(cb_start_export, inputs=[ex_merged, ex_ref, ex_base, ex_output, ex_work, ex_block, ex_min_cos, ex_strict, ex_keep, ex_dry], outputs=[ex_status, ex_log])
                ex_stop.click(cb_stop_export, outputs=[ex_status, ex_log])
                ex_refresh.click(_export_refresh, outputs=[ex_status, ex_log])

            # ------------------------------------------------------------------ Inference Studio
            with gr.Tab("Inference Studio"):
                with gr.Row():
                    with gr.Column(scale=5, elem_classes=["zen-card"]):
                        gr.HTML('<div class="zen-eyebrow">Inference studio</div><div class="zen-h">Generate with a trained / merged model</div>')
                        in_model = gr.Textbox(label="Model path (base, mobile, or merged bundle)", value=DEFAULTS["merged_mobile_dir"], elem_classes=["zen-mono"])
                        with gr.Row():
                            in_kind = gr.Dropdown(label="Pipeline kind", choices=["auto", "base", "mobile"], value="auto")
                            in_dtype = gr.Dropdown(label="dtype", choices=["auto", "fp16", "bf16"], value="auto")
                            in_steps = gr.Number(label="Denoise steps (20 base / 4 mobile)", value=20, precision=0)
                        in_adapter = gr.Textbox(label="Adapter to merge on the fly (optional; leave blank to use model path directly)", value="", elem_classes=["zen-mono"])
                        with gr.Row():
                            in_scale = gr.Slider(label="Adapter scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            in_cache = gr.Textbox(label="Merged cache directory (for on-the-fly adapter merge)", value=f"{DEFAULTS['root']}/merged/infer_cache", elem_classes=["zen-mono"])
                        in_repo = gr.Textbox(label="DreamLite2 repo", value=DEFAULTS["dreamlite_repo"], elem_classes=["zen-mono"])
                        in_prompt = gr.Textbox(
                            label="Prompt", lines=4,
                            value="Close-up portrait of an Indian woman with natural skin texture, clear brown eyes and a gentle smile showing natural teeth, soft window light, 85mm lens, sharp detail.",
                        )
                        in_negative = gr.Textbox(label="Negative prompt (edit mode / optional)", value="")
                        with gr.Row():
                            in_width = gr.Number(label="Width", value=1024, precision=0)
                            in_height = gr.Number(label="Height", value=1024, precision=0)
                            in_guidance = gr.Number(label="CFG guidance (base)", value=7.5)
                        with gr.Row():
                            in_text_guidance = gr.Number(label="Edit text guidance", value=4.0)
                            in_image_guidance = gr.Number(label="Edit image guidance", value=1.5)
                            in_seed = gr.Number(label="Seed", value=42, precision=0)
                            in_count = gr.Number(label="Images", value=1, precision=0)
                        in_ref = gr.Image(label="Reference image (optional → edit mode)", type="pil", height=180)
                        in_out = gr.Textbox(label="Inference output directory", value=DEFAULTS["inference_dir"], elem_classes=["zen-mono"])
                        with gr.Row():
                            in_generate = gr.Button("Generate", variant="primary", scale=2)
                            in_unload = gr.Button("Unload model", variant="secondary", scale=1)
                            in_recent_refresh = gr.Button("Refresh recent", variant="secondary", scale=1)
                    with gr.Column(scale=6):
                        in_status = gr.HTML('<div class="zen-banner"><span class="zen-pill">idle</span> Load a model and generate an image.</div>')
                        in_gallery = gr.Gallery(label="Generated images", columns=3, height=420)
                        gr.HTML('<div class="zen-eyebrow" style="margin-top:8px">recent outputs</div>')
                        in_recent = gr.Gallery(label="Recent outputs in inference directory", columns=4, height=260)
                in_generate.click(
                    cb_generate,
                    inputs=[
                        in_model, in_kind, in_adapter, in_scale, in_cache, in_repo, in_dtype,
                        in_prompt, in_negative, in_width, in_height, in_steps, in_guidance,
                        in_text_guidance, in_image_guidance, in_seed, in_count, in_out, in_ref,
                    ],
                    outputs=[in_status, in_gallery, in_recent],
                )
                in_unload.click(cb_unload_inference, outputs=[in_status])
                in_recent_refresh.click(cb_refresh_inference, inputs=[in_out], outputs=[in_recent])

            # ------------------------------------------------------------------ Guide
            with gr.Tab("Guide"):
                gr.Markdown(
                    "### Workflow\n"
                    "1. **Workspace** — set the GDrive root and all paths, click **Create folders**, then **Validate paths**.\n"
                    "2. **Train** — put `metadata.jsonl` (or image + `.txt` sidecars) in the dataset directory. Configure rank, alpha, "
                    "dropout, target preset, learning rate, steps, batch/accum, dtype and preview sampling. Start training; "
                    "watch the live loss curve, log and preview samples saved under the sample directory.\n"
                    "3. **Merge** — merge the trained adapter into Base (20-step validation) and/or Mobile (4-step). "
                    "Use scale 1.0 / 0.75 / 0.5 sweeps with different output paths to compare.\n"
                    "4. **Android Export** — point at the merged Mobile bundle and the original Android DLPK `.bin`; "
                    "the converter patches the ONNX `MatMulNBits` weights and writes a new verified DLPK `.bin`.\n"
                    "5. **Inference Studio** — point at a merged model (or base/mobile + adapter for on-the-fly merge), "
                    "write prompts, optionally attach a reference image for edit mode, and generate. Outputs are saved to your chosen path.\n\n"
                    "### Notes\n"
                    "- **Base vs Mobile**: Base is 20-step CFG; Mobile is 4-step CFG-free. Enable `CFG-free sampling` in the Train tab when "
                    "sampling a Mobile checkpoint.\n"
                    "- **GDrive**: mount Drive before launching (or use the Workspace button). Paths are ordinary filesystem paths, so "
                    "`/content/drive/MyDrive/...` works everywhere.\n"
                    "- **Android export**: requires `onnx`, `onnxruntime` and `huggingface_hub`; the original Android DLPK bundle is "
                    "downloaded automatically if missing. Standard `attn_ffn` LoRAs map to the transformer ONNX nodes; extra modules "
                    "outside the Android graph (e.g. some `all_linear` targets) are reported as unmapped.\n"
                    "- **UI**: ZenKit-inspired calm workspace and theme tokens (Midnight, Tokyo Night, Forest, Isotope, Nynxz) — switch "
                    "themes from the top-right selector. UI adaptation inspired by Nynxz/ZenKit (MIT).\n"
                    "- **Content/rights**: DreamLite2 weights are CC BY-NC 4.0; train/use personally and respect dataset/image rights."
                )

        # timer: live status/log/metrics/samples refresh
        if hasattr(gr, "Timer"):
            timer = gr.Timer(2.5)
            timer.tick(
                fn=lambda out_dir, sample_dir, banner_html: (
                    *_train_refresh(out_dir, sample_dir),
                    *_merge_refresh(),
                    *_export_refresh(),
                    backend.runtime_banner(JOBS, backend.drive_mounted()),
                ),
                inputs=[tr_output, tr_sample_dir, banner],
                outputs=[tr_status, tr_log, tr_chart, tr_samples, tr_sample_info, mg_status, mg_log, ex_status, ex_log, banner],
            )
    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue(default_concurrency_limit=4)
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
    launch_kwargs = getattr(demo, "_studio_launch_kwargs", {})
    demo.launch(server_name="0.0.0.0", server_port=port, share=share, show_error=True, **launch_kwargs)
