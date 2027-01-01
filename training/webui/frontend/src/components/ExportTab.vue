<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import {
  ZenButton,
  ZenField,
  ZenInput,
  ZenNumber,
  ZenScroll,
  ZenSection,
  ZenSections,
  ZenSplit,
  ZenSwitch,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { post } from '../api'
import { studio } from '../store'
import LogPanel from './LogPanel.vue'

const busy = ref(false)
const message = ref('')
const messageKind = ref<'ok' | 'warn' | 'danger' | ''>('')

const cfg = reactive({
  merged_bundle: '',
  reference_bundle: '',
  base_bundle: '',
  output: '',
  work_dir: '',
  block: 32,
  min_cos: 0.995,
  strict: false,
  keep_work: false,
  dry_run: false,
})

function defaultsFromPaths() {
  cfg.merged_bundle = studio.paths.merged_mobile_dir
  cfg.reference_bundle = studio.paths.mobile_checkpoint
  cfg.base_bundle = studio.paths.android_base_bundle
  cfg.output = `${studio.paths.android_dir}/DreamLite2-android-lora.bin`
  cfg.work_dir = `${studio.paths.android_dir}/work`
}
onMounted(defaultsFromPaths)

const job = computed(() => studio.jobs.export || null)
const active = computed(() => !!studio.active && studio.active.kind === 'export')
const statusLabel = computed(() => {
  if (studio.active && studio.active.kind !== 'export') return `${studio.active.kind} busy`
  if (active.value) return 'running'
  if (job.value) return job.value.returncode === 0 ? 'finished' : `exited ${job.value.returncode}`
  return 'idle'
})
const statusKind = computed(() => {
  if (studio.active && studio.active.kind !== 'export') return 'warn'
  if (active.value) return 'ok'
  if (job.value) return job.value.returncode === 0 ? 'ok' : 'danger'
  return ''
})

async function start() {
  busy.value = true
  message.value = ''
  try {
    await post('/api/export/start', { ...cfg, name: cfg.output.split(/[\\/]/).filter(Boolean).pop() || 'android-export' })
    message.value = 'Android export job started.'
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
            <ZenToolbar title="Android Export" icon="mdi mdi-android">
              <span class="tb-meta">merged Mobile → ONNX → DLPK</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad">
              <ZenSections>
                <ZenSection title="Inputs" icon="mdi mdi-package-variant-closed" :open="true">
                  <div class="form-stack">
                    <ZenField label="Merged mobile bundle" stack hint="Merged bundle, transformer dir, or safetensors file.">
                      <ZenInput v-model="cfg.merged_bundle" />
                    </ZenField>
                    <ZenField label="Reference original mobile bundle" stack hint="Used to match ONNX nodes and detect changed keys.">
                      <ZenInput v-model="cfg.reference_bundle" />
                    </ZenField>
                    <ZenField label="Original Android DLPK .bin" stack hint="Graph template; auto-downloads if missing.">
                      <ZenInput v-model="cfg.base_bundle" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="Output & work" icon="mdi mdi-export-variant" :open="true">
                  <div class="form-stack">
                    <ZenField label="Output Android DLPK .bin" stack>
                      <ZenInput v-model="cfg.output" />
                    </ZenField>
                    <ZenField label="Work directory" stack hint="Extracted + patched ONNX files.">
                      <ZenInput v-model="cfg.work_dir" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="Quantization & matching" icon="mdi mdi-tune-variant" :open="true">
                  <div class="form-stack">
                    <div class="form-grid">
                      <ZenField label="Quant block size" stack>
                        <ZenNumber v-model="cfg.block" :min="8" :max="256" :step="8" />
                      </ZenField>
                      <ZenField label="Minimum mapping cosine" stack>
                        <ZenNumber v-model="cfg.min_cos" :min="0.9" :max="1" :step="0.001" :precision="3" />
                      </ZenField>
                    </div>
                    <div class="switch-stack">
                      <label class="switch-row"><ZenSwitch v-model="cfg.strict" /><span>Strict: fail on unmapped changed keys</span></label>
                      <label class="switch-row"><ZenSwitch v-model="cfg.keep_work" /><span>Keep extracted work files</span></label>
                      <label class="switch-row"><ZenSwitch v-model="cfg.dry_run" /><span>Dry run (map + patch ONNX only)</span></label>
                    </div>
                    <p class="hint-text">Patches 8-bit asymmetric block-32 MatMulNBits weights in the Android split ONNX, repacks the DLPK and verifies every file hash. Use bf16 merge output for the cleanest changed-key list.</p>
                  </div>
                </ZenSection>
              </ZenSections>
            </div>
          </ZenScroll>
          <template #footer>
            <div class="pane-footer">
              <ZenButton variant="primary" icon="mdi mdi-android" :disabled="busy || !!studio.active" @click="start">
                {{ busy ? 'Starting…' : 'Export Android DLPK' }}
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
            <ZenToolbar title="Export run" icon="mdi mdi-console">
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
                <div class="section-title"><span>Android export log</span><span class="tb-meta">tail</span></div>
                <LogPanel title="export.log" :log="studio.logs.export" empty-text="Start an export to stream mapping, quantization and DLPK verification here." min-height="420px" />
              </section>
            </div>
          </ZenScroll>
        </ZenView>
      </template>
    </ZenSplit>
  </div>
</template>
