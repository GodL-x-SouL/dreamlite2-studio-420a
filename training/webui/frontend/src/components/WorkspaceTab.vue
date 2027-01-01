<script setup lang="ts">
import { ref } from 'vue'
import {
  ZenButton,
  ZenField,
  ZenIcon,
  ZenInput,
  ZenRow,
  ZenScroll,
  ZenSection,
  ZenSections,
  ZenSelect,
  ZenSplit,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { post } from '../api'
import { studio } from '../store'
import ImageGrid from './ImageGrid.vue'

const busy = ref('')
const message = ref('')
const messageKind = ref<'ok' | 'warn' | 'danger' | ''>('')
const prepareRows = ref<any[]>([])
const checks = ref<any[]>([])
const mountMsg = ref('')
const dsMode = ref('generate')
const dsSummary = ref('')
const dsGallery = ref<any[]>([])
const dsCount = ref('0')
const dsBusy = ref(false)

function setMsg(text: string, kind: 'ok' | 'warn' | 'danger' | '' = 'ok') {
  message.value = text
  messageKind.value = kind
}

async function applyRoot() {
  busy.value = 'apply'
  try {
    await studio.applyRoot()
    setMsg('Applied root to all subpaths.', 'ok')
  } catch (e: any) {
    setMsg(e.message || String(e), 'danger')
  } finally {
    busy.value = ''
  }
}

async function prepare() {
  busy.value = 'prepare'
  try {
    const data = await studio.prepare()
    prepareRows.value = data.rows || []
    setMsg(data.message || 'Folders prepared.', data.failed?.length ? 'warn' : 'ok')
    await studio.poll()
  } catch (e: any) {
    setMsg(e.message || String(e), 'danger')
  } finally {
    busy.value = ''
  }
}

async function validate() {
  busy.value = 'validate'
  try {
    const data = await studio.validate()
    checks.value = data.checks || []
    setMsg(`Validated ${checks.value.length} items.`, checks.value.every((c) => c.ok) ? 'ok' : 'warn')
    studio.runtime = data.runtime || studio.runtime
  } catch (e: any) {
    setMsg(e.message || String(e), 'danger')
  } finally {
    busy.value = ''
  }
}

async function mountDrive() {
  busy.value = 'mount'
  try {
    const data = await studio.mountDrive()
    mountMsg.value = data.message || ''
    await studio.poll()
  } catch (e: any) {
    mountMsg.value = e.message || String(e)
  } finally {
    busy.value = ''
  }
}

async function inspect() {
  dsBusy.value = true
  try {
    const data = await post('/api/dataset/inspect', { path: studio.paths.dataset_dir, mode: dsMode.value })
    dsSummary.value = data.summary || ''
    dsGallery.value = data.gallery || []
    dsCount.value = String(data.count ?? data.gallery?.length ?? 0)
  } catch (e: any) {
    dsSummary.value = e.message || String(e)
    dsGallery.value = []
  } finally {
    dsBusy.value = false
  }
}
</script>

<template>
  <div class="tab-root">
    <ZenSplit
      :panes="[
        { size: 430, min: 350, max: 580 },
        { size: 0.6, min: 420 },
      ]"
      direction="horizontal"
      gutter="line"
    >
      <template #pane-0>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Workspace" icon="mdi mdi-folder-cog-outline">
              <span class="tb-meta">paths · folders · dataset</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad">
              <ZenSections>
                <ZenSection title="Google Drive root" icon="mdi-google-drive" :open="true">
                  <template #meta>editable</template>
                  <ZenField label="Workspace root" stack hint="Subpaths below stay individually editable.">
                    <ZenInput v-model="studio.paths.root" placeholder="/content/drive/MyDrive/DreamLite2-Training" />
                  </ZenField>
                  <ZenRow :gap="6" style="margin-top: 8px">
                    <ZenButton icon="mdi mdi-arrow-down-bold-box-outline" :disabled="busy === 'apply'" @click="applyRoot">
                      Apply root
                    </ZenButton>
                    <ZenButton variant="primary" icon="mdi mdi-folder-plus-outline" :disabled="busy === 'prepare'" @click="prepare">
                      Create folders
                    </ZenButton>
                  </ZenRow>
                  <ZenRow :gap="6" style="margin-top: 6px">
                    <ZenButton icon="mdi mdi-check-decagram-outline" :disabled="busy === 'validate'" @click="validate">
                      Validate paths
                    </ZenButton>
                    <ZenButton icon="mdi mdi-google-drive" :disabled="busy === 'mount'" @click="mountDrive">
                      Mount Drive
                    </ZenButton>
                  </ZenRow>
                </ZenSection>

                <ZenSection title="Storage paths" icon="mdi mdi-folder-tree-outline" :open="true">
                  <template #meta>{{ studio.paths.root ? 'gdrive' : 'local' }}</template>
                  <div class="form-stack">
                    <ZenField label="Dataset directory" stack>
                      <ZenInput v-model="studio.paths.dataset_dir" />
                    </ZenField>
                    <ZenField label="Adapter output directory" stack>
                      <ZenInput v-model="studio.paths.adapter_dir" />
                    </ZenField>
                    <ZenField label="Cache directory" stack>
                      <ZenInput v-model="studio.paths.cache_dir" />
                    </ZenField>
                    <ZenField label="Preview samples directory" stack>
                      <ZenInput v-model="studio.paths.sample_dir" />
                    </ZenField>
                    <ZenField label="Merged base output" stack>
                      <ZenInput v-model="studio.paths.merged_base_dir" />
                    </ZenField>
                    <ZenField label="Merged mobile output" stack>
                      <ZenInput v-model="studio.paths.merged_mobile_dir" />
                    </ZenField>
                    <ZenField label="Android output directory" stack>
                      <ZenInput v-model="studio.paths.android_dir" />
                    </ZenField>
                    <ZenField label="Inference output directory" stack>
                      <ZenInput v-model="studio.paths.inference_dir" />
                    </ZenField>
                    <ZenField label="Original Android DLPK bundle" stack hint="Auto-downloaded by the exporter if missing.">
                      <ZenInput v-model="studio.paths.android_base_bundle" />
                    </ZenField>
                    <ZenField label="Job logs directory" stack>
                      <ZenInput v-model="studio.paths.logs_dir" />
                    </ZenField>
                  </div>
                </ZenSection>

                <ZenSection title="Runtime & checkpoints" icon="mdi mdi-cube-outline" :open="false">
                  <template #meta>models</template>
                  <div class="form-stack">
                    <ZenField label="DreamLite2 repo" stack>
                      <ZenInput v-model="studio.paths.dreamlite_repo" />
                    </ZenField>
                    <ZenField label="Base checkpoint bundle" stack>
                      <ZenInput v-model="studio.paths.base_checkpoint" />
                    </ZenField>
                    <ZenField label="Mobile checkpoint bundle" stack>
                      <ZenInput v-model="studio.paths.mobile_checkpoint" />
                    </ZenField>
                  </div>
                </ZenSection>
              </ZenSections>
            </div>
          </ZenScroll>
        </ZenView>
      </template>

      <template #pane-1>
        <ZenView :pad="false" :scroll="false">
          <template #toolbar>
            <ZenToolbar title="Workspace status" icon="mdi mdi-check-decagram-outline">
              <span class="tb-meta">{{ checks.length ? `${checks.filter((c) => c.ok).length}/${checks.length} ok` : 'ready' }}</span>
            </ZenToolbar>
          </template>
          <ZenScroll>
            <div class="pane-pad stack-lg">
              <div v-if="message" class="status-banner" :class="messageKind">
                <ZenIcon :icon="messageKind === 'danger' ? 'mdi-alert-circle-outline' : messageKind === 'warn' ? 'mdi-alert-outline' : 'mdi-check-circle-outline'" />
                <span>{{ message }}</span>
              </div>

              <div v-if="mountMsg" class="status-banner">
                <ZenIcon icon="mdi-google-drive" />
                <span>{{ mountMsg }}</span>
              </div>

              <section v-if="prepareRows.length" class="status-card">
                <div class="card-head">
                  <span><i class="mdi mdi-folder-check-outline" /> Folder state</span>
                  <span class="tb-meta">{{ prepareRows.filter((r) => r.state === 'exists').length }} exist</span>
                </div>
                <div class="check-grid">
                  <div v-for="row in prepareRows" :key="row.key" class="check-row" :class="{ ok: row.state === 'exists', warn: row.state !== 'exists' }">
                    <ZenIcon :icon="row.state === 'exists' ? 'mdi-check-circle' : 'mdi-alert-circle-outline'" />
                    <div class="check-body">
                      <span class="check-name">{{ row.key }}</span>
                      <span class="check-note">{{ row.path }}</span>
                    </div>
                    <span class="pill" :class="row.state === 'exists' ? 'ok' : 'warn'">{{ row.state }}</span>
                  </div>
                </div>
              </section>

              <section v-if="checks.length" class="status-card">
                <div class="card-head">
                  <span><i class="mdi mdi-shield-check-outline" /> Path validation</span>
                  <span class="tb-meta">{{ checks.filter((c) => !c.ok).length }} warnings</span>
                </div>
                <div class="check-grid">
                  <div v-for="c in checks" :key="c.name" class="check-row" :class="{ ok: c.ok, warn: !c.ok }">
                    <ZenIcon :icon="c.ok ? 'mdi-check-circle' : 'mdi-alert-circle-outline'" />
                    <div class="check-body">
                      <span class="check-name">{{ c.name }}</span>
                      <span class="check-note">{{ c.note }}</span>
                    </div>
                    <span class="pill" :class="c.ok ? 'ok' : 'warn'">{{ c.ok ? 'ok' : 'check' }}</span>
                  </div>
                </div>
              </section>

              <section class="status-card">
                <div class="card-head">
                  <span><i class="mdi mdi-image-multiple-outline" /> Dataset preview</span>
                  <span class="tb-meta">{{ dsCount }} samples</span>
                </div>
                <ZenRow :gap="6" style="margin-bottom: 8px">
                  <ZenSelect v-model="dsMode" :options="[{ value: 'generate', label: 'Generate (T2I)' }, { value: 'edit', label: 'Edit (source → target)' }]" style="min-width: 190px" />
                  <ZenButton variant="primary" icon="mdi mdi-magnify" :disabled="dsBusy" @click="inspect">
                    {{ dsBusy ? 'Inspecting…' : 'Inspect dataset' }}
                  </ZenButton>
                </ZenRow>
                <div v-if="dsSummary" class="ds-summary">{{ dsSummary }}</div>
                <ImageGrid
                  :items="dsGallery"
                  :columns="4"
                  empty-title="No dataset preview"
                  empty-text="Point at a dataset folder with metadata.jsonl or image sidecars, then inspect."
                />
              </section>
            </div>
          </ZenScroll>
        </ZenView>
      </template>
    </ZenSplit>
  </div>
</template>
