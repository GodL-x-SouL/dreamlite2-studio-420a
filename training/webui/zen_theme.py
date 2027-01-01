"""ZenKit-inspired theme tokens and Gradio CSS for DreamLite2 Studio.

The token names and several packs (Midnight, Tokyo Night, Forest, Isotope, Nynxz)
are adapted from ZenKit's theme packs (MIT, https://github.com/Nynxz/ZenKit):
semantic surface / text / accent / border tokens plus compact controls, mono
labels and calm card surfaces.
"""

THEMES = {
    "midnight": {
        "label": "Midnight",
        "bg": "oklch(0.12 0.05 270)",
        "surface": "oklch(0.15 0.05 270)",
        "surface2": "oklch(0.2 0.05 270)",
        "surface3": "oklch(0.25 0.05 270)",
        "text": "oklch(0.9 0.02 270)",
        "muted": "oklch(0.66 0.05 270)",
        "border": "oklch(0.3 0.05 270)",
        "input": "oklch(0.3 0.05 270)",
        "primary": "oklch(0.72 0.15 280)",
        "primary_text": "oklch(0.12 0.05 270)",
        "danger": "oklch(0.6 0.2 30)",
        "warn": "#d97706",
        "ok": "#16a34a",
        "radius": "8px",
    },
    "tokyo-night": {
        "label": "Tokyo Night",
        "bg": "#1a1b26",
        "surface": "#1f2335",
        "surface2": "#24283b",
        "surface3": "#292e42",
        "text": "#c0caf5",
        "muted": "#737aa2",
        "border": "#3b4261",
        "input": "#24283b",
        "primary": "#7aa2f7",
        "primary_text": "#1a1b26",
        "danger": "#f7768e",
        "warn": "#e0af68",
        "ok": "#9ece6a",
        "radius": "8px",
    },
    "forest": {
        "label": "Forest",
        "bg": "oklch(0.12 0.04 145)",
        "surface": "oklch(0.15 0.04 145)",
        "surface2": "oklch(0.2 0.05 140)",
        "surface3": "oklch(0.25 0.05 140)",
        "text": "oklch(0.85 0.05 140)",
        "muted": "oklch(0.62 0.05 140)",
        "border": "oklch(0.3 0.05 140)",
        "input": "oklch(0.3 0.05 140)",
        "primary": "oklch(0.68 0.15 140)",
        "primary_text": "oklch(0.1 0.05 140)",
        "danger": "oklch(0.55 0.15 20)",
        "warn": "#d97706",
        "ok": "#22c55e",
        "radius": "8px",
    },
    "isotope": {
        "label": "Isotope",
        "bg": "#0b0b0c",
        "surface": "#141416",
        "surface2": "#1c1c1f",
        "surface3": "#232327",
        "text": "#f2eee6",
        "muted": "#9c978c",
        "border": "#2a2a2e",
        "input": "#26262a",
        "primary": "#d7ff3b",
        "primary_text": "#0b0b0c",
        "danger": "#ff5a4e",
        "warn": "#ffb547",
        "ok": "#4fdc9a",
        "radius": "4px",
    },
    "nynxz": {
        "label": "Nynxz",
        "bg": "oklch(0.145 0.008 320)",
        "surface": "oklch(0.185 0.01 320)",
        "surface2": "oklch(0.245 0.014 320)",
        "surface3": "oklch(0.32 0.06 320)",
        "text": "oklch(0.96 0.005 320)",
        "muted": "oklch(0.67 0.025 320)",
        "border": "oklch(0.285 0.016 320)",
        "input": "oklch(0.265 0.014 320)",
        "primary": "oklch(0.795 0.121 320.4)",
        "primary_text": "oklch(0.17 0.03 320)",
        "danger": "oklch(0.55 0.21 28)",
        "warn": "#d97706",
        "ok": "#22c55e",
        "radius": "8px",
    },
}

THEME_OPTIONS = "\n".join(
    f'<option value="{k}">{v["label"]}</option>' for k, v in THEMES.items()
)

HEADER_HTML = f"""
<div class="zen-header">
  <div class="zen-brand">
    <div class="zen-mark">DL<span>2</span></div>
    <div>
      <div class="zen-title">DreamLite2 Studio</div>
      <div class="zen-sub">train · sample · merge · android export · inference</div>
    </div>
  </div>
  <div class="zen-head-right">
    <span class="zen-chip">ZenKit-inspired</span>
    <label class="zen-theme-label" for="zen-theme-select">theme</label>
    <select id="zen-theme-select" class="zen-select">{THEME_OPTIONS}</select>
  </div>
</div>
"""

THEME_JS = """
() => {
  const apply = (id) => {
    if (!id) return;
    document.documentElement.dataset.theme = id;
    try { localStorage.setItem('dl2-zen-theme', id); } catch (e) {}
    const sel = document.getElementById('zen-theme-select');
    if (sel && sel.value !== id) sel.value = id;
  };
  let saved = 'midnight';
  try { saved = localStorage.getItem('dl2-zen-theme') || 'midnight'; } catch (e) {}
  apply(saved);
  document.addEventListener('change', (e) => {
    if (e.target && e.target.id === 'zen-theme-select') apply(e.target.value);
  });
}
"""


def _theme_vars() -> str:
    blocks = []
    for key, t in THEMES.items():
        vars_ = ";".join(f"--zen-{k.replace('_', '-')}:{v}" for k, v in t.items() if k != "label")
        blocks.append(f'html[data-theme="{key}"]{{{vars_}}}')
    return "\n".join(blocks)


def build_css() -> str:
    return f"""
{_theme_vars()}
:root {{
  --zen-bg:#0f1117; --zen-surface:#171a22; --zen-surface2:#202530; --zen-surface3:#2a3040;
  --zen-text:#e8ecf4; --zen-muted:#98a2b3; --zen-border:#2a2f3a; --zen-input:#202530;
  --zen-primary:#f2b84b; --zen-primary-text:#1a1300; --zen-danger:#ff6b6b; --zen-warn:#f59e0b;
  --zen-ok:#22c55e; --zen-radius:8px;
  --zen-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --zen-sans: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
}}
html, body, .gradio-container {{
  background: var(--zen-bg) !important;
  color: var(--zen-text) !important;
  font-family: var(--zen-sans) !important;
}}
.gradio-container {{ max-width: 1500px !important; margin: 0 auto !important; padding: 0 14px 40px !important; }}
footer {{ display: none !important; }}
.zen-header {{
  display:flex; align-items:center; justify-content:space-between; gap:16px;
  padding:14px 16px; margin:10px 0 12px; background:var(--zen-surface);
  border:1px solid var(--zen-border); border-radius:calc(var(--zen-radius) + 4px);
}}
.zen-brand {{ display:flex; align-items:center; gap:12px; }}
.zen-mark {{
  width:38px; height:38px; display:grid; place-items:center; border-radius:10px;
  background:var(--zen-primary); color:var(--zen-primary-text); font-weight:800; font-size:14px;
  letter-spacing:-.04em; box-shadow:0 0 0 1px color-mix(in srgb, var(--zen-primary) 55%, transparent);
}}
.zen-mark span {{ opacity:.7; }}
.zen-title {{ font-size:17px; font-weight:750; letter-spacing:-.01em; }}
.zen-sub {{ color:var(--zen-muted); font-size:11px; font-family:var(--zen-mono); margin-top:2px; }}
.zen-head-right {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
.zen-chip {{
  border:1px solid var(--zen-border); border-radius:999px; padding:4px 9px;
  color:var(--zen-muted); font-size:11px; font-family:var(--zen-mono);
}}
.zen-theme-label {{ color:var(--zen-muted); font-size:11px; font-family:var(--zen-mono); }}
.zen-select, select {{
  background:var(--zen-input) !important; color:var(--zen-text) !important;
  border:1px solid var(--zen-border) !important; border-radius:var(--zen-radius) !important;
  padding:5px 8px !important; font-size:12px !important;
}}
.zen-banner {{
  display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:8px 12px; margin:0 0 12px;
  background:var(--zen-surface); border:1px solid var(--zen-border); border-radius:var(--zen-radius);
  font-family:var(--zen-mono); font-size:11px; color:var(--zen-muted);
}}
.zen-pill {{
  display:inline-flex; align-items:center; gap:5px; border:1px solid var(--zen-border);
  border-radius:999px; padding:3px 8px; background:var(--zen-surface2); color:var(--zen-text);
}}
.zen-pill.ok {{ border-color:color-mix(in srgb, var(--zen-ok) 55%, var(--zen-border)); color:var(--zen-ok); }}
.zen-pill.warn {{ border-color:color-mix(in srgb, var(--zen-warn) 55%, var(--zen-border)); color:var(--zen-warn); }}
.zen-pill.danger {{ border-color:color-mix(in srgb, var(--zen-danger) 55%, var(--zen-border)); color:var(--zen-danger); }}
.zen-card {{
  background:var(--zen-surface) !important; border:1px solid var(--zen-border) !important;
  border-radius:var(--zen-radius) !important; padding:12px !important;
}}
.zen-card-2 {{
  background:var(--zen-surface2) !important; border:1px solid var(--zen-border) !important;
  border-radius:var(--zen-radius) !important; padding:10px !important;
}}
.zen-eyebrow {{
  color:var(--zen-muted); font-family:var(--zen-mono); font-size:10px; letter-spacing:.12em;
  text-transform:uppercase; margin:2px 0 4px;
}}
.zen-h {{
  font-size:15px; font-weight:700; letter-spacing:-.01em; margin:0 0 4px;
}}
.zen-muted {{ color:var(--zen-muted); font-size:12px; }}
.zen-mono textarea, .zen-mono input, .zen-mono {{ font-family:var(--zen-mono) !important; font-size:12px !important; }}
.zen-log textarea {{
  font-family:var(--zen-mono) !important; font-size:11.5px !important; line-height:1.45 !important;
  background:#0b0d12 !important; color:#dbe3f0 !important;
}}
.zen-chart svg {{ width:100%; height:auto; display:block; border-radius:var(--zen-radius); }}
/* Gradio chrome */
.gradio-container .block, .gradio-container .form, .gradio-container .panel,
.gradio-container .gr-box, .gradio-container .gr-panel, .gradio-container .accordion {{
  background:var(--zen-surface) !important; border-color:var(--zen-border) !important;
  color:var(--zen-text) !important; border-radius:var(--zen-radius) !important;
}}
.gradio-container .block {{ box-shadow:none !important; }}
.gradio-container .form {{ border:1px solid var(--zen-border) !important; padding:10px !important; }}
.gradio-container label, .gradio-container .label-wrap, .gradio-container .label-wrap span,
.gradio-container .info, .gradio-container .gr-form label {{
  color:var(--zen-muted) !important; font-size:11.5px !important;
}}
.gradio-container input[type="text"], .gradio-container input[type="number"],
.gradio-container input[type="password"], .gradio-container textarea {{
  background:var(--zen-input) !important; color:var(--zen-text) !important;
  border:1px solid var(--zen-border) !important; border-radius:var(--zen-radius) !important;
  font-size:12.5px !important;
}}
.gradio-container input:focus, .gradio-container textarea:focus {{
  border-color:var(--zen-primary) !important; box-shadow:0 0 0 1px var(--zen-primary) !important;
}}
.gradio-container button.gr-button, .gradio-container button.primary,
.gradio-container button.secondary, .gradio-container .gr-button {{
  border-radius:var(--zen-radius) !important; border:1px solid var(--zen-border) !important;
  font-weight:600 !important; font-size:12.5px !important; min-height:34px !important;
  transition:all .12s ease !important;
}}
.gradio-container button.primary, .gradio-container .gr-button-primary {{
  background:var(--zen-primary) !important; color:var(--zen-primary-text) !important;
  border-color:var(--zen-primary) !important;
}}
.gradio-container button.primary:hover {{ filter:brightness(1.08); }}
.gradio-container button.secondary, .gradio-container .gr-button-secondary {{
  background:var(--zen-surface2) !important; color:var(--zen-text) !important;
}}
.gradio-container button.secondary:hover {{ background:var(--zen-surface3) !important; }}
.gradio-container button.stop, .gradio-container button[data-testid="stop"] {{
  background:color-mix(in srgb, var(--zen-danger) 80%, var(--zen-surface)) !important;
  color:#fff !important;
}}
.gradio-container .tabs {{ border:none !important; }}
.gradio-container .tab-nav {{
  border-bottom:1px solid var(--zen-border) !important; gap:4px !important; margin-bottom:10px !important;
  background:transparent !important;
}}
.gradio-container .tab-nav button {{
  border:1px solid transparent !important; border-radius:var(--zen-radius) var(--zen-radius) 0 0 !important;
  color:var(--zen-muted) !important; font-size:12.5px !important; font-weight:600 !important;
  padding:8px 12px !important; background:transparent !important;
}}
.gradio-container .tab-nav button.selected {{
  color:var(--zen-primary) !important; border-color:var(--zen-border) !important;
  border-bottom-color:var(--zen-surface) !important; background:var(--zen-surface) !important;
}}
.gradio-container .tabitem {{ border:none !important; padding:0 !important; background:transparent !important; }}
.gradio-container .gallery {{ background:#0b0d12 !important; border:1px solid var(--zen-border) !important; }}
.gradio-container .gallery .thumbnail-item {{ border-radius:var(--zen-radius) !important; }}
.gradio-container .file-preview, .gradio-container .image-container {{
  background:var(--zen-surface2) !important; border-color:var(--zen-border) !important;
}}
.gradio-container .gr-accordion, .gradio-container .accordion {{
  border:1px solid var(--zen-border) !important; background:var(--zen-surface) !important;
}}
.gradio-container .dropdown-arrow, .gradio-container .icon-button-wrapper {{ color:var(--zen-muted) !important; }}
.gradio-container .progress-bar {{ background:var(--zen-primary) !important; }}
.gradio-container .wrap .wrap-inner {{ background:var(--zen-surface2) !important; }}
.gradio-container .empty {{ color:var(--zen-muted) !important; }}
.gradio-container a {{ color:var(--zen-primary) !important; }}
.gradio-container code, .gradio-container pre {{
  font-family:var(--zen-mono) !important; background:var(--zen-surface2) !important;
  color:var(--zen-text) !important;
}}
.gradio-container .zen-log textarea {{ min-height:260px !important; }}
.gradio-container .zen-status {{ font-size:12px; color:var(--zen-text); }}
.gradio-container .zen-status code {{ padding:1px 4px; }}
@media (max-width: 760px) {{
  .zen-header {{ align-items:flex-start; flex-direction:column; }}
  .zen-head-right {{ width:100%; }}
}}
"""
