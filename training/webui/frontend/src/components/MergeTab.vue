<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  ZenButton,
  ZenField,
  ZenInput,
  ZenNumber,
  ZenRow,
  ZenScroll,
  ZenSection,
  ZenSections,
  ZenSelect,
  ZenSlider,
  ZenSplit,
  ZenSwitch,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { post } from '../api'
import { studio } from '../store'
import { MODEL_DEFAULTS, MODEL_LABELS, MODEL_OPTIONS, type ModelKind } from '../presets'
import LogPanel from './LogPanel.vue'

const busy = ref(false)
const message = ref('')
const messageKind = ref<'ok' | 'warn' | 'danger' | ''>('')

const cfg = studio.forms.merge

function checkpointFor(kind: ModelKind) {
  return kind === 'mobile' ? studio.paths.mobile_checkpoint : studio.paths.base_checkpoint
}
function outputFor(kind: ModelKind) {
  return kind === 'mobile' ? studio.paths.merged_mobile_dir : studio.paths.merged_base_dir
}

onMounted(() => {
  if (!cfg.checkpoint) cfg.checkpoint = checkpointFor(cfg.model_kind)
  if (!cfg.adapter) cfg.adapter = studio.paths.adapter_dir
  if (!cfg.output) cfg.output = outputFor(cfg.model_kind)
})

watch(
  () => cfg.model_kind,
  (kind, old) => {
    if (!old || kind === old) return
    const modelKind = kind as ModelKind
    cfg.checkpoint = checkpointFor(modelKind)
    cfg.output = outputFor(modelKind)
    Object.assign(cfg, MODEL_DEFAULTS[modelKind].merge)
    message.value = `${MODEL_LABELS[modelKind]} merge preset applied: ${modelKind === 'mobile' ? 'Mobile' : 'Base'} checkpoint → ${cfg.output}.`
    messageKind.value = 'ok'
  },
)

const job = computed(() => studio.jobs.merge || null)
const active = computed(() => !!studio.active && studio.active.kind === 'merge')
const statusLabel = computed(() => {
  if (studio.active && studio.active.kind !== 'merge') return `${studio.active.kind} busy`
  if (active.value) return 'running'
  if (job.value) return job.value.returncode === 0 ? 'finished' : `exited ${job.value.returncode}`
  return 'idle'
})
const statusKind = computed(() => {
  if (studio.active && studio.active.kind !== 'merge') return 'warn'
  if (active.value) return 'ok'
  if (job.value) return job.value.returncode === 0 ? 'ok' : 'danger'
  return ''
})

async function start() {
  busy.value = true
  message.value = ''
  try {
    await post('/api/merge/start', { ...cfg, dreamlite_repo: studio.paths.dreamlite_repo, name: cfg.output.split(/[\\/]/).filter(Boolean).pop() || 'merge' })
    message.value = 'Merge job started.'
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
        { size: 430, min: 350, max: 580 },
        { size: 0.6, min: 430 },
      ]"
      direction="horizontal"
      gutter="line"
    >
      <template #pane-0>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Merge" icon="mdi mdi-merge">
              <span class="tb-meta">LoRA → Base / Mobile bundle</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad">
              <ZenSections>
                <ZenSection title="Merge target" icon="mdi mdi-target" :open="true">
                  <template #meta>{{ cfg.mode }}</template>
                  <div class="form-stack">
                    <ZenField label="Model preset" stack hint="Base → merged base output; Mobile → merged mobile output.">
                      <ZenSelect v-model="cfg.model_kind" :options="MODEL_OPTIONS" />
                    </ZenField>
                    <ZenField label="Checkpoint bundle" stack hint="Base or Mobile checkpoint to merge into.">
                      <ZenInput v-model="cfg.checkpoint" />
                    </ZenField>
                    <ZenField label="Adapter directory" stack hint="Must contain adapter_config.json.">
                      <ZenInput v-model="cfg.adapter" />
                    </ZenField>
                    <ZenField label="Merged output directory" stack>
                      <ZenInput v-model="cfg.output" />
                    </ZenField>
                    <ZenField label="DreamLite2 repo" stack>
                      <ZenInput v-model="studio.paths.dreamlite_repo" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="Strength & output" icon="mdi mdi-tune-variant" :open="true">
                  <template #meta>scale {{ cfg.scale.toFixed(2) }}</template>
                  <div class="form-stack">
                    <ZenField label="LoRA scale" stack>
                      <div class="slider-row">
                        <ZenSlider v-model="cfg.scale" :min="0" :max="1.5" :step="0.05" />
                        <span class="mono-readout">{{ cfg.scale.toFixed(2) }}</span>
                      </div>
                    </ZenField>
                    <div class="form-grid">
                      <ZenField label="Output dtype" stack hint="bf16 is cleanest for Android export.">
                        <ZenSelect v-model="cfg.dtype" :options="['bf16', 'fp16', 'fp32']" />
                      </ZenField>
                      <ZenField label="Mode" stack>
                        <ZenSelect v-model="cfg.mode" :options="[{ value: 'bundle', label: 'Full bundle' }, { value: 'transformer_dir', label: 'Transformer only' }]" />
                      </ZenField>
                    </div>
                    <label class="switch-row"><ZenSwitch v-model="cfg.overwrite" /><span>Overwrite existing output</span></label>
                    <p class="hint-text">Bundle mode copies the full checkpoint and replaces the transformer safetensors — use it for Inference Studio and Android export. Sweep scale 0.5 / 0.75 / 1.0 into separate output paths to compare.</p>
                  </div>
                </ZenSection>
              </ZenSections>
            </div>
          </ZenScroll>
          <template #footer>
            <div class="pane-footer">
              <ZenButton variant="primary" icon="mdi mdi-merge" :disabled="busy || !!studio.active" @click="start">
                {{ busy ? 'Starting…' : 'Start merge' }}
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
            <ZenToolbar title="Merge run" icon="mdi mdi-console">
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
                <div class="section-title"><span>Merge log</span><span class="tb-meta">tail</span></div>
                <LogPanel title="merge.log" :log="studio.logs.merge" empty-text="Start a merge to stream the log here." min-height="360px" />
              </section>
            </div>
          </ZenScroll>
        </ZenView>
      </template>
    </ZenSplit>
  </div>
</template>
