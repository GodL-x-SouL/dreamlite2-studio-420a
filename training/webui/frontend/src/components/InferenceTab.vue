<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  ZenButton,
  ZenField,
  ZenIconButton,
  ZenInput,
  ZenNumber,
  ZenRow,
  ZenScroll,
  ZenSection,
  ZenSections,
  ZenSelect,
  ZenSlider,
  ZenSplit,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { imageItems, post } from '../api'
import { studio } from '../store'
import { MODEL_DEFAULTS, MODEL_LABELS, MODEL_OPTIONS, type ModelKind } from '../presets'
import ImageGrid from './ImageGrid.vue'

const busy = ref(false)
const message = ref('')
const messageKind = ref<'ok' | 'warn' | 'danger' | ''>('')
const generated = ref<any[]>([])
const info = ref('')
const fileInput = ref<HTMLInputElement | null>(null)
const refData = ref<string | null>(null)
const refName = ref('')

const cfg = studio.forms.inference

function checkpointFor(kind: ModelKind) {
  return kind === 'mobile' ? studio.paths.mobile_checkpoint : studio.paths.base_checkpoint
}

onMounted(() => {
  if (!cfg.model_path) cfg.model_path = checkpointFor(cfg.model_kind)
  if (!cfg.merged_cache_dir) cfg.merged_cache_dir = `${studio.paths.root}/merged/infer_cache`
})

watch(
  () => cfg.model_kind,
  (kind, old) => {
    if (!old || kind === old) return
    const modelKind = kind as ModelKind
    const preset = MODEL_DEFAULTS[modelKind].inference
    cfg.model_path = checkpointFor(modelKind)
    Object.assign(cfg, preset)
    message.value = `${MODEL_LABELS[modelKind]} preset applied: ${preset.steps} steps, ${modelKind === 'mobile' ? 'CFG-free' : `CFG ${preset.guidance}`}.`
    messageKind.value = 'ok'
  },
)

const recent = computed(() => imageItems(studio.inferenceRecent))

function pickFile() {
  fileInput.value?.click()
}
function onFile(e: Event) {
  const f = (e.target as HTMLInputElement).files?.[0]
  if (!f) return
  refName.value = f.name
  const reader = new FileReader()
  reader.onload = () => {
    refData.value = String(reader.result || '')
  }
  reader.readAsDataURL(f)
}
function clearRef() {
  refData.value = null
  refName.value = ''
  if (fileInput.value) fileInput.value.value = ''
}

async function generate() {
  busy.value = true
  message.value = ''
  info.value = ''
  try {
    const data = await post('/api/inference/generate', {
      ...cfg,
      dreamlite_repo: studio.paths.dreamlite_repo,
      output_dir: studio.paths.inference_dir,
      reference_image: refData.value,
    })
    generated.value = imageItems(data.saved || [])
    info.value = data.info || ''
    message.value = `Generated ${data.saved?.length || 0} image(s).`
    messageKind.value = 'ok'
    await studio.poll()
  } catch (e: any) {
    message.value = e.message || String(e)
    messageKind.value = 'danger'
  } finally {
    busy.value = false
  }
}

async function unload() {
  busy.value = true
  try {
    const data = await post('/api/inference/unload', {})
    message.value = data.message || 'Model unloaded.'
    messageKind.value = 'ok'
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
        { size: 450, min: 370, max: 600 },
        { size: 0.6, min: 430 },
      ]"
      direction="horizontal"
      gutter="line"
    >
      <template #pane-0>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Inference Studio" icon="mdi mdi-image-multiple-outline">
              <span class="tb-meta">T2I · edit · adapter on the fly</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad">
              <ZenSections>
                <ZenSection title="Model" icon="mdi mdi-cube-outline" :open="true">
                  <template #meta>{{ cfg.pipeline_kind }}</template>
                  <div class="form-stack">
                    <ZenField label="Model preset" stack hint="Base: 20 steps, CFG 7.5. Mobile: 4 steps, CFG-free.">
                      <ZenSelect v-model="cfg.model_kind" :options="MODEL_OPTIONS" />
                    </ZenField>
                    <ZenField label="Model path" stack hint="Base, Mobile, or merged bundle. Selecting a preset fills the matching checkpoint.">
                      <ZenInput v-model="cfg.model_path" />
                    </ZenField>
                    <div class="form-grid three">
                      <ZenField label="Pipeline" stack>
                        <ZenSelect v-model="cfg.pipeline_kind" :options="['auto', 'base', 'mobile']" />
                      </ZenField>
                      <ZenField label="dtype" stack>
                        <ZenSelect v-model="cfg.dtype" :options="['auto', 'fp16', 'bf16']" />
                      </ZenField>
                      <ZenField label="Steps" stack hint="20 base / 4 mobile">
                        <ZenNumber v-model="cfg.steps" :min="1" :max="50" :step="1" />
                      </ZenField>
                    </div>
                    <ZenField label="Adapter on the fly" stack hint="Optional: merge this adapter into a cache first.">
                      <ZenInput v-model="cfg.adapter_path" placeholder="optional adapter directory" />
                    </ZenField>
                    <ZenField label="Adapter scale" stack>
                      <div class="slider-row">
                        <ZenSlider v-model="cfg.scale" :min="0" :max="1.5" :step="0.05" />
                        <span class="mono-readout">{{ cfg.scale.toFixed(2) }}</span>
                      </div>
                    </ZenField>
                    <ZenField label="Merged cache directory" stack>
                      <ZenInput v-model="cfg.merged_cache_dir" />
                    </ZenField>
                    <ZenField label="DreamLite2 repo" stack>
                      <ZenInput v-model="studio.paths.dreamlite_repo" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="Prompt" icon="mdi mdi-text-box-outline" :open="true">
                  <div class="form-stack">
                    <ZenField label="Prompt" stack>
                      <ZenInput v-model="cfg.prompt" type="textarea" :rows="4" autosize />
                    </ZenField>
                    <ZenField label="Negative prompt" stack hint="Edit mode / optional.">
                      <ZenInput v-model="cfg.negative_prompt" type="textarea" :rows="2" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="Generation" icon="mdi mdi-tune-variant" :open="true">
                  <div class="form-stack">
                    <div class="form-grid">
                      <ZenField label="Width" stack>
                        <ZenNumber v-model="cfg.width" :min="64" :max="2048" :step="32" />
                      </ZenField>
                      <ZenField label="Height" stack>
                        <ZenNumber v-model="cfg.height" :min="64" :max="2048" :step="32" />
                      </ZenField>
                    </div>
                    <div class="form-grid three">
                      <ZenField label="CFG guidance (Base)" stack hint="Mobile is CFG-free">
                        <ZenNumber v-model="cfg.guidance" :min="0" :max="20" :step="0.5" />
                      </ZenField>
                      <ZenField label="Text guidance" stack>
                        <ZenNumber v-model="cfg.text_guidance" :min="0" :max="20" :step="0.5" />
                      </ZenField>
                      <ZenField label="Image guidance" stack>
                        <ZenNumber v-model="cfg.image_guidance" :min="0" :max="20" :step="0.5" />
                      </ZenField>
                    </div>
                    <div class="form-grid">
                      <ZenField label="Seed" stack>
                        <ZenNumber v-model="cfg.seed" :min="0" :max="999999999" :step="1" />
                      </ZenField>
                      <ZenField label="Images" stack>
                        <ZenNumber v-model="cfg.count" :min="1" :max="8" :step="1" />
                      </ZenField>
                    </div>
                    <ZenField label="Output directory" stack>
                      <ZenInput v-model="studio.paths.inference_dir" />
                    </ZenField>
                    <ZenField label="Reference image" stack hint="Optional — switches generation to edit mode.">
                      <div class="ref-row">
                        <input ref="fileInput" type="file" accept="image/*" hidden @change="onFile" />
                        <ZenButton icon="mdi mdi-image-plus-outline" @click="pickFile">{{ refData ? 'Replace image' : 'Choose image' }}</ZenButton>
                        <span v-if="refName" class="ref-name">{{ refName }}</span>
                        <ZenIconButton v-if="refData" icon="mdi-close" title="Clear reference image" @click="clearRef" />
                        <img v-if="refData" :src="refData" class="ref-thumb" alt="reference" />
                      </div>
                    </ZenField>
                  </div>
                </ZenSection>
              </ZenSections>
            </div>
          </ZenScroll>
          <template #footer>
            <div class="pane-footer">
              <ZenButton variant="primary" icon="mdi mdi-auto-fix" :disabled="busy || !!studio.active" @click="generate">
                {{ busy ? 'Generating…' : 'Generate' }}
              </ZenButton>
              <ZenButton icon="mdi mdi-eject" :disabled="busy" @click="unload">Unload model</ZenButton>
              <ZenButton icon="mdi mdi-refresh" :disabled="busy" @click="studio.poll()">Refresh recent</ZenButton>
            </div>
          </template>
        </ZenView>
      </template>

      <template #pane-1>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Output" icon="mdi mdi-image-outline">
              <span class="tb-meta">{{ generated.length ? `${generated.length} new` : 'studio canvas' }}</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad stack-lg">
              <div v-if="message" class="status-banner" :class="messageKind">
                <i class="mdi mdi-information-outline" />
                <span>{{ message }}</span>
              </div>
              <div v-if="studio.active" class="status-banner warn">
                <i class="mdi mdi-alert-outline" />
                <span>A {{ studio.active.kind }} job is running; inference is disabled until it finishes.</span>
              </div>

              <section>
                <div class="section-title"><span>Generated images</span><span class="tb-meta">this run</span></div>
                <div v-if="info" class="ds-summary">{{ info }}</div>
                <ImageGrid
                  :items="generated"
                  :columns="2"
                  empty-title="No image generated yet"
                  empty-text="Load a model, write a prompt and press Generate. Reference image enables edit mode."
                />
              </section>

              <section>
                <div class="section-title"><span>Recent outputs</span><span class="tb-meta">{{ studio.paths.inference_dir }}</span></div>
                <ImageGrid
                  :items="recent"
                  :columns="4"
                  empty-title="No recent outputs"
                  empty-text="Images saved to the inference directory appear here."
                />
              </section>
            </div>
          </ZenScroll>
        </ZenView>
      </template>
    </ZenSplit>
  </div>
</template>
