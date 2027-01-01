<script setup lang="ts">
import {
  ZenButton,
  ZenLotus,
  ZenScroll,
  ZenSection,
  ZenSections,
  ZenSplit,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { studio } from '../store'

const steps = [
  {
    icon: 'mdi-folder-cog-outline',
    title: 'Workspace',
    body: 'Point the root and every subpath at your mounted Google Drive, create the folders, validate checkpoints/GPU, and inspect the dataset before training.',
  },
  {
    icon: 'mdi-creation',
    title: 'Train',
    body: 'LoRA on Base (20-step CFG) or Mobile (4-step CFG-free). The live adapter writes preview samples at each interval, while loss metrics stream to the chart and log.',
  },
  {
    icon: 'mdi-merge',
    title: 'Merge',
    body: 'Merge an adapter into Base or Mobile as a full bundle. Use bf16 for the cleanest Android export; sweep scale 0.5 / 0.75 / 1.0 into separate outputs.',
  },
  {
    icon: 'mdi-android',
    title: 'Android Export',
    body: 'Patch the merged Mobile safetensors into the Android split-ONNX DLPK, re-quantize changed MatMulNBits weights, repack and verify every file hash.',
  },
  {
    icon: 'mdi-image-multiple-outline',
    title: 'Inference Studio',
    body: 'Load Base, Mobile or a merged bundle; optionally merge an adapter into a cache on the fly. T2I or edit with a reference image; PNG + JSON metadata saved to your path.',
  },
]
</script>

<template>
  <div class="tab-root">
    <ZenSplit
      :panes="[
        { size: 430, min: 350, max: 560 },
        { size: 0.6, min: 430 },
      ]"
      direction="horizontal"
      gutter="line"
    >
      <template #pane-0>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Guide" icon="mdi mdi-book-open-variant">
              <span class="tb-meta">workflow · notes</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad">
              <ZenSections>
                <ZenSection title="Workflow" icon="mdi mdi-map-marker-path" :open="true">
                  <div class="guide-steps">
                    <div v-for="(s, i) in steps" :key="s.title" class="guide-step">
                      <div class="guide-num">{{ i + 1 }}</div>
                      <div>
                        <div class="guide-title"><i class="mdi" :class="s.icon" />{{ s.title }}</div>
                        <p class="guide-body">{{ s.body }}</p>
                      </div>
                    </div>
                  </div>
                </ZenSection>

                <ZenSection title="Notes" icon="mdi mdi-information-outline" :open="true">
                  <ul class="guide-list">
                    <li><b>Base vs Mobile:</b> Base is 20-step CFG; Mobile is 4-step CFG-free. Enable CFG-free sampling when previewing a Mobile checkpoint.</li>
                    <li><b>Android export:</b> requires <code>onnx</code>, <code>onnxruntime</code> and <code>huggingface_hub</code>. Standard <code>attn_ffn</code> LoRAs map to the transformer ONNX nodes; <code>all_linear</code> may touch modules outside the graph and is reported as unmapped.</li>
                    <li><b>GDrive:</b> mount Drive before launching, or use the Workspace button. Paths are plain filesystem paths.</li>
                    <li><b>Rights:</b> DreamLite2 weights are CC BY-NC 4.0; train and use personally, respecting dataset/image rights.</li>
                  </ul>
                </ZenSection>
              </ZenSections>
            </div>
          </ZenScroll>
        </ZenView>
      </template>

      <template #pane-1>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="About this UI" icon="mdi mdi-spa-outline">
              <span class="tb-meta">ZenKit UI</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad stack-lg">
              <section class="status-card guide-hero">
                <ZenLotus class="guide-lotus" water />
                <div>
                  <div class="guide-hero-title">DreamLite2 Studio</div>
                  <p class="guide-body">
                    A standalone Vue frontend built with ZenKit's actual <code>@nynxz/zenkit-ui</code> components and
                    theme engine, paired with the Python training, merge, Android DLPK export and inference backend.
                  </p>
                </div>
              </section>
              <section class="status-card">
                <div class="card-head"><span><i class="mdi mdi-palette-outline" /> Themes</span><span class="tb-meta">27 packs</span></div>
                <p class="guide-body">
                  All built-in ZenKit theme packs are registered at runtime. Pick one from the header; packs that support
                  both dark and light expose a mode toggle beside the selector. Theme choice persists in local storage.
                </p>
              </section>
              <section class="status-card">
                <div class="card-head"><span><i class="mdi mdi-server-outline" /> Backend</span><span class="tb-meta">FastAPI</span></div>
                <p class="guide-body">
                  Training, merge and export run as managed subprocesses with live logs. Inference loads lazily on the GPU
                  and unloads on demand. API endpoints live under <code>/api/*</code>; media is served from <code>/api/media</code>.
                </p>
                <div class="kv-grid">
                  <div><span class="k">repo root</span><span class="v">{{ studio.runtime.repo_root || '—' }}</span></div>
                  <div><span class="k">app dir</span><span class="v">{{ studio.runtime.app_dir || '—' }}</span></div>
                  <div><span class="k">runtime</span><span class="v">{{ studio.runtime.is_colab ? 'Colab' : 'Local' }}</span></div>
                  <div><span class="k">gpu</span><span class="v">{{ studio.runtime.gpu?.name }} {{ studio.runtime.gpu?.vram }}</span></div>
                </div>
              </section>
            </div>
          </ZenScroll>
        </ZenView>
      </template>
    </ZenSplit>
  </div>
</template>
