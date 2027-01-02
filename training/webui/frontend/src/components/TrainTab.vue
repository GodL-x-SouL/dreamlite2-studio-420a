<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  ZenButton,
  ZenCheckbox,
  ZenField,
  ZenInput,
  ZenNumber,
  ZenRow,
  ZenScroll,
  ZenSection,
  ZenSections,
  ZenSelect,
  ZenSplit,
  ZenSwitch,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { imageItems, post } from '../api'
import { studio } from '../store'
import { DEFAULT_SAMPLE_PROMPTS, MODEL_DEFAULTS, MODEL_LABELS, MODEL_OPTIONS, type ModelKind } from '../presets'
import ImageGrid from './ImageGrid.vue'
import LogPanel from './LogPanel.vue'
import LossChart from './LossChart.vue'

const busy = ref(false)
const message = ref('')
const messageKind = ref<'ok' | 'warn' | 'danger' | ''>('')

const cfg = studio.forms.train

const lrE5 = computed({
  get: () => Number((Number(cfg.lr || 0) * 1e5).toFixed(3)),
  set: (v: number) => {
    cfg.lr = Number((Number(v || 0) * 1e-5).toFixed(8))
  },
})

let promptTimer: ReturnType<typeof setTimeout> | undefined

async function loadDatasetPrompts(force = false) {
  const dir = (studio.paths.dataset_dir || '').trim()
  if (!dir) return
  try {
    const data = await post('/api/dataset/inspect', { path: dir, mode: cfg.mode })
    const prompts = Array.isArray(data.sample_prompts)
      ? data.sample_prompts.filter((p: any) => typeof p === 'string' && p.trim())
      : []
    if (!prompts.length) return
    const joined = prompts.join('\n')
    const untouched =
      !cfg.sample_prompts.trim() ||
      cfg.sample_prompts === DEFAULT_SAMPLE_PROMPTS ||
      cfg.sample_prompts === cfg.sample_prompts_auto
    if (force || untouched) {
      cfg.sample_prompts = joined
      cfg.sample_prompts_auto = joined
      message.value = `Loaded ${prompts.length} preview prompt(s) from the dataset.`
      messageKind.value = 'ok'
    }
  } catch {
    // Dataset folder may not exist yet while the user is typing a path.
  }
}

onMounted(async () => {
  if (!cfg.checkpoint) {
    cfg.checkpoint = cfg.model_kind === 'mobile' ? studio.paths.mobile_checkpoint : studio.paths.base_checkpoint
  }
  await loadDatasetPrompts()
})

watch(
  () => studio.paths.dataset_dir,
  () => {
    if (!studio.ready) return
    if (promptTimer) clearTimeout(promptTimer)
    promptTimer = setTimeout(() => loadDatasetPrompts(false), 500)
  },
)

watch(
  () => cfg.model_kind,
  (kind, old) => {
    if (!old || kind === old) return
    const modelKind = kind as ModelKind
    const preset = MODEL_DEFAULTS[modelKind]
    cfg.checkpoint = modelKind === 'mobile' ? studio.paths.mobile_checkpoint : studio.paths.base_checkpoint
    Object.assign(cfg, preset.train)
    message.value = `${MODEL_LABELS[modelKind]} preset applied: ${preset.train.sample_steps} preview steps, ${preset.train.sample_cfg_free ? 'CFG-free' : `CFG ${preset.train.sample_guidance}`}, lr ${preset.train.lr.toExponential(2)}, max steps ${preset.train.max_steps}.`
    messageKind.value = 'ok'
  },
)

const job = computed(() => studio.jobs.train || null)
const active = computed(() => !!studio.active && studio.active.kind === 'train')
const samples = computed(() => imageItems(studio.samples))
const statusLabel = computed(() => {
  if (studio.active && studio.active.kind !== 'train') return `${studio.active.kind} busy`
  if (active.value) return 'running'
  if (job.value) return job.value.returncode === 0 ? 'finished' : `exited ${job.value.returncode}`
  return 'idle'
})
const statusKind = computed(() => {
  if (studio.active && studio.active.kind !== 'train') return 'warn'
  if (active.value) return 'ok'
  if (job.value) return job.value.returncode === 0 ? 'ok' : 'danger'
  return ''
})

async function start() {
  busy.value = true
  message.value = ''
  try {
    const outputDir = studio.paths.adapter_dir
    await post('/api/train/start', {
      ...cfg,
      dreamlite_repo: studio.paths.dreamlite_repo,
      dataset_dir: studio.paths.dataset_dir,
      output_dir: outputDir,
      cache_dir: studio.paths.cache_dir,
      sample_dir: studio.paths.sample_dir,
      run_name: outputDir.split(/[\\/]/).filter(Boolean).pop() || 'train',
    })
    message.value = 'Training job started.'
    messageKind.value = 'ok'
    await studio.poll()
  } catch (e: any) {
    message.value = e.message || String(e)
    messageKind.value = 'danger'
  } finally {
    busy.value = false
  }
}

async function stop() {
  busy.value = true
  try {
    const data = await studio.stopJob()
    message.value = data.message || 'Stop requested.'
    messageKind.value = 'warn'
    await studio.poll()
  } catch (e: any) {
    message.value = e.message || String(e)
    messageKind.value = 'danger'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="tab-root">
    <ZenSplit
      :panes="[
        { size: 440, min: 360, max: 590 },
        { size: 0.6, min: 430 },
      ]"
      direction="horizontal"
      gutter="line"
    >
      <template #pane-0>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Train" icon="mdi mdi-creation">
              <span class="tb-meta">LoRA · previews · metrics</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad">
              <ZenSections>
                <ZenSection title="Checkpoint & dataset" icon="mdi mdi-cube-outline" :open="true">
                  <div class="form-stack">
                    <div class="form-grid">
                      <ZenField label="Model preset" stack hint="Applies checkpoint, preview steps/CFG, lr and max steps for Base or Mobile.">
                        <ZenSelect v-model="cfg.model_kind" :options="MODEL_OPTIONS" />
                      </ZenField>
                      <ZenField label="Training checkpoint" stack hint="Base 20-step CFG or Mobile 4-step bundle.">
                        <ZenInput v-model="cfg.checkpoint" />
                      </ZenField>
                    </div>
                    <ZenField label="DreamLite2 repo" stack>
                      <ZenInput v-model="studio.paths.dreamlite_repo" />
                    </ZenField>
                    <div class="form-grid">
                      <ZenField label="Mode" stack>
                        <ZenSelect v-model="cfg.mode" :options="[{ value: 'generate', label: 'Generate' }, { value: 'edit', label: 'Edit' }]" />
                      </ZenField>
                      <ZenField label="Output dtype" stack>
                        <ZenSelect v-model="cfg.dtype" :options="['auto', 'fp16', 'bf16', 'fp32']" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="Dataset directory" stack>
                        <ZenInput v-model="studio.paths.dataset_dir" />
                      </ZenField>
                      <ZenField label="Image fit" stack hint="Pad preserves full hands/body; crop is the legacy square crop.">
                        <ZenSelect
                          v-model="cfg.image_fit"
                          :options="[
                            { value: 'pad', label: 'Pad (preserve full image)' },
                            { value: 'crop', label: 'Center crop (legacy)' },
                            { value: 'stretch', label: 'Stretch' },
                          ]"
                        />
                      </ZenField>
                    </div>
                    <ZenField label="Adapter output directory" stack>
                      <ZenInput v-model="studio.paths.adapter_dir" />
                    </ZenField>
                    <div class="form-grid">
                      <ZenField label="Cache directory" stack>
                        <ZenInput v-model="studio.paths.cache_dir" />
                      </ZenField>
                      <ZenField label="Preview samples directory" stack>
                        <ZenInput v-model="studio.paths.sample_dir" />
                      </ZenField>
                    </div>
                    <ZenField label="Default caption" stack hint="Used only when sidecar captions are missing.">
                      <ZenInput v-model="cfg.default_prompt" placeholder="optional fallback caption" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="LoRA & schedule" icon="mdi mdi-tune-variant" :open="true">
                  <template #meta>{{ cfg.rank }} rank · {{ cfg.max_steps }} steps</template>
                  <div class="form-stack">
                    <div class="form-grid">
                      <ZenField label="Target preset" stack>
                        <ZenSelect v-model="cfg.target_preset" :options="['attn_ffn', 'attn', 'all_linear']" />
                      </ZenField>
                      <ZenField label="Resolution" stack>
                        <ZenNumber v-model="cfg.resolution" :min="256" :max="2048" :step="64" />
                      </ZenField>
                    </div>
                    <div class="form-grid three">
                      <ZenField label="Rank" stack>
                        <ZenNumber v-model="cfg.rank" :min="1" :max="256" :step="1" />
                      </ZenField>
                      <ZenField label="Alpha (0=rank)" stack>
                        <ZenNumber v-model="cfg.alpha" :min="0" :max="512" :step="1" />
                      </ZenField>
                      <ZenField label="Dropout" stack>
                        <ZenNumber v-model="cfg.dropout" :min="0" :max="1" :step="0.05" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="Learning rate (×1e-5)" stack hint="Enter 4 for 4e-5, 5 for 5e-5. No tiny decimal typing.">
                        <div class="slider-row">
                          <ZenNumber v-model="lrE5" :min="0.1" :max="100" :step="0.5" :precision="2" />
                          <span class="mono-readout">{{ Number(cfg.lr).toExponential(2) }}</span>
                        </div>
                      </ZenField>
                      <ZenField label="Weight decay" stack>
                        <ZenNumber v-model="cfg.weight_decay" :min="0" :max="1" :step="0.0001" :precision="5" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="Max optimizer steps" stack>
                        <ZenNumber v-model="cfg.max_steps" :min="1" :max="100000" :step="50" />
                      </ZenField>
                      <ZenField label="Save every" stack>
                        <ZenNumber v-model="cfg.save_every" :min="0" :max="100000" :step="50" />
                      </ZenField>
                    </div>
                    <div class="form-grid three">
                      <ZenField label="Batch" stack>
                        <ZenNumber v-model="cfg.batch_size" :min="1" :max="32" :step="1" />
                      </ZenField>
                      <ZenField label="Grad accum" stack>
                        <ZenNumber v-model="cfg.grad_accum" :min="1" :max="128" :step="1" />
                      </ZenField>
                      <ZenField label="Log every" stack>
                        <ZenNumber v-model="cfg.log_every" :min="1" :max="1000" :step="1" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="Sigma sampling" stack>
                        <ZenSelect v-model="cfg.sigma_sampling" :options="['logit_normal', 'uniform']" />
                      </ZenField>
                      <ZenField label="Seed" stack>
                        <ZenNumber v-model="cfg.seed" :min="0" :max="999999999" :step="1" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="CFG / caption dropout" stack>
                        <ZenNumber v-model="cfg.cfg_dropout" :min="0" :max="1" :step="0.05" />
                      </ZenField>
                      <ZenField label="Resume adapter" stack>
                        <ZenInput v-model="cfg.resume_adapter" placeholder="optional adapter dir" />
                      </ZenField>
                    </div>
                    <div class="switch-stack">
                      <label class="switch-row"><ZenSwitch v-model="cfg.rebuild_cache" /><span>Rebuild cache</span></label>
                      <label class="switch-row"><ZenSwitch v-model="cfg.no_gradient_checkpointing" /><span>Disable gradient checkpointing</span></label>
                    </div>
                  </div>
                </ZenSection>

                <ZenSection title="Preview samples" icon="mdi mdi-image-multiple-outline" :open="true">
                  <template #meta>{{ cfg.sample_every ? `every ${cfg.sample_every}` : 'off' }}</template>
                  <div class="form-stack">
                    <div class="form-grid three">
                      <ZenField label="Sample every" stack hint="0 = off">
                        <ZenNumber v-model="cfg.sample_every" :min="0" :max="100000" :step="25" />
                      </ZenField>
                      <ZenField label="Denoise steps" stack hint="20 base / 4 mobile">
                        <ZenNumber v-model="cfg.sample_steps" :min="1" :max="50" :step="1" />
                      </ZenField>
                      <ZenField label="Guidance" stack>
                        <ZenNumber v-model="cfg.sample_guidance" :min="0" :max="20" :step="0.5" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="Sample seed" stack>
                        <ZenNumber v-model="cfg.sample_seed" :min="0" :max="999999999" :step="1" />
                      </ZenField>
                      <ZenField label="CFG-free sampling" stack hint="Enable for Mobile checkpoints">
                        <label class="switch-row"><ZenSwitch v-model="cfg.sample_cfg_free" /><span>{{ cfg.sample_cfg_free ? 'CFG-free' : 'CFG' }}</span></label>
                      </ZenField>
                    </div>
                    <ZenField label="Preview prompts (one per line)" stack>
                      <ZenInput v-model="cfg.sample_prompts" type="textarea" :rows="4" />
                    </ZenField>
                    <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
                      <ZenButton icon="mdi mdi-database-import-outline" :disabled="busy" @click="loadDatasetPrompts(true)">
                        Load prompts from dataset
                      </ZenButton>
                      <span class="tb-meta">Auto-loads sampler_prompts.txt when present in the dataset folder.</span>
                    </div>
                  </div>
                </ZenSection>
              </ZenSections>
            </div>
          </ZenScroll>
          <template #footer>
            <div class="pane-footer">
              <ZenButton variant="primary" icon="mdi mdi-play" :disabled="busy || !!studio.active" @click="start">
                {{ busy ? 'Starting…' : 'Start training' }}
              </ZenButton>
              <ZenButton icon="mdi mdi-stop" :disabled="busy || !studio.active" @click="stop">Stop</ZenButton>
              <ZenButton icon="mdi mdi-refresh" :disabled="busy" @click="studio.poll()">Refresh</ZenButton>
            </div>
          </template>
        </ZenView>
      </template>

      <template #pane-1>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Training run" icon="mdi mdi-chart-timeline-variant">
              <span class="pill" :class="statusKind">{{ statusLabel }}</span>
              <span v-if="job?.elapsed != null" class="tb-meta">{{ Math.round(job.elapsed) }}s</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad stack-lg">
              <div v-if="message" class="status-banner" :class="messageKind">
                <i class="mdi mdi-information-outline" />
                <span>{{ message }}</span>
              </div>
              <div v-if="job?.log_path" class="path-line">
                <i class="mdi mdi-file-document-outline" />
                <span>{{ job.log_path }}</span>
              </div>

              <section>
                <div class="section-title"><span>Loss curve</span><span class="tb-meta">{{ studio.metrics.length }} log points</span></div>
                <LossChart :metrics="studio.metrics" />
              </section>

              <section>
                <div class="section-title">
                  <span>Live preview samples</span>
                  <span class="tb-meta">{{ samples.length ? 'latest step' : 'from the live adapter' }}</span>
                </div>
                <div v-if="studio.sampleInfo && samples.length" class="ds-summary">{{ studio.sampleInfo }}</div>
                <ImageGrid
                  :items="samples"
                  :columns="3"
                  empty-title="No preview samples yet"
                  empty-text="Samples appear at each preview interval and at the final step."
                />
              </section>

              <section>
                <div class="section-title"><span>Training log</span><span class="tb-meta">tail</span></div>
                <LogPanel title="train.log" :log="studio.logs.train" empty-text="Start training to stream the log here." />
              </section>
            </div>
          </ZenScroll>
        </ZenView>
      </template>
    </ZenSplit>
  </div>
</template>
