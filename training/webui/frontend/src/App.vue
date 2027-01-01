<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  ZenButton,
  ZenEmpty,
  ZenIcon,
  ZenIconButton,
  ZenLotus,
  ZenSelect,
  ZenToggleGroup,
  ZenToolbar,
  ZenView,
} from '@nynxz/zenkit-ui'
import { studio } from './store'
import { applyTheme, savedTheme, themeModes, themeOptions } from './theme'
import WorkspaceTab from './components/WorkspaceTab.vue'
import TrainTab from './components/TrainTab.vue'
import MergeTab from './components/MergeTab.vue'
import ExportTab from './components/ExportTab.vue'
import InferenceTab from './components/InferenceTab.vue'
import GuideTab from './components/GuideTab.vue'

const tabs = [
  { value: 'workspace', label: 'Workspace', icon: 'mdi mdi-folder-cog-outline' },
  { value: 'train', label: 'Train', icon: 'mdi mdi-creation' },
  { value: 'merge', label: 'Merge', icon: 'mdi mdi-merge' },
  { value: 'export', label: 'Android', icon: 'mdi mdi-android' },
  { value: 'inference', label: 'Inference', icon: 'mdi mdi-image-multiple-outline' },
  { value: 'guide', label: 'Guide', icon: 'mdi mdi-book-open-variant' },
]
const isMobile = ref(false)
let mq: MediaQueryList | null = null
function syncMobile() {
  isMobile.value = !!mq?.matches
}
const tabComponents: Record<string, any> = {
  workspace: WorkspaceTab,
  train: TrainTab,
  merge: MergeTab,
  export: ExportTab,
  inference: InferenceTab,
  guide: GuideTab,
}

const themeList = themeOptions()
const saved = savedTheme()
const themeId = ref(saved.id)
const themeMode = ref(saved.mode)
const activeComponent = computed(() => tabComponents[studio.tab] || WorkspaceTab)
const modes = computed(() => themeModes(themeId.value))
const themeName = computed(() => themeList.find((t) => t.value === themeId.value)?.label || themeId.value)

function applyCurrentTheme() {
  themeMode.value = applyTheme(themeId.value, themeMode.value)
}
watch([themeId, themeMode], applyCurrentTheme)

function toggleMode() {
  const list = modes.value
  if (list.length < 2) return
  themeMode.value = themeMode.value === 'dark' ? 'light' : 'dark'
}

let timer: ReturnType<typeof setInterval> | null = null
onMounted(async () => {
  mq = window.matchMedia('(max-width: 900px)')
  syncMobile()
  mq.addEventListener?.('change', syncMobile)
  const params = new URLSearchParams(window.location.search)
  const qtab = params.get('tab')
  if (qtab && tabComponents[qtab]) studio.tab = qtab
  const qtheme = params.get('theme')
  if (qtheme && themeList.some((t) => t.value === qtheme)) themeId.value = qtheme
  applyCurrentTheme()
  await studio.bootstrap()
  timer = setInterval(() => {
    if (!document.hidden && studio.ready) studio.poll()
  }, 2500)
})
onBeforeUnmount(() => {
  if (timer) clearInterval(timer)
  mq?.removeEventListener?.('change', syncMobile)
})

const activeLabel = computed(() => {
  if (!studio.active) return ''
  return `${studio.active.kind} · ${studio.active.name} · ${Math.round(studio.active.elapsed || 0)}s`
})
const gpuLabel = computed(() => {
  const g = studio.runtime.gpu || ({} as any)
  return g.available ? `${g.name}${g.vram ? ' · ' + g.vram : ''}` : 'CPU / no GPU'
})
</script>

<template>
  <ZenView class="studio-shell" :scroll="false" :pad="false">
    <template #toolbar>
      <header class="studio-top">
        <div class="brand">
          <ZenLotus class="brand-lotus" :breathing="!!studio.active" water />
          <div class="brand-text">
            <div class="brand-name">DreamLite2</div>
            <div class="brand-sub">Studio</div>
          </div>
        </div>
        <nav class="studio-nav">
          <ZenToggleGroup v-model="studio.tab" :options="tabs" :collapse="isMobile" :size="isMobile ? 'sm' : 'md'" />
        </nav>
        <div class="top-right">
          <span class="runtime-pill" :class="{ ok: studio.runtime.gpu?.available }" :title="gpuLabel">
            <i class="mdi mdi-expansion-card" /><span class="pill-text">{{ gpuLabel }}</span>
          </span>
          <span class="runtime-pill" :class="{ ok: studio.runtime.drive_mounted }" :title="studio.runtime.drive_mounted ? 'Google Drive mounted' : 'Google Drive not mounted'">
            <i class="mdi mdi-google-drive" /><span class="pill-text">{{ studio.runtime.drive_mounted ? 'Drive' : 'No Drive' }}</span>
          </span>
          <ZenSelect v-model="themeId" :options="themeList" class="theme-select" />
          <ZenIconButton
            v-if="modes.length > 1"
            :icon="themeMode === 'dark' ? 'mdi mdi-weather-night' : 'mdi mdi-white-balance-sunny'"
            :title="`Switch to ${themeMode === 'dark' ? 'light' : 'dark'} mode`"
            @click="toggleMode"
          />
          <ZenIconButton icon="mdi mdi-refresh" title="Refresh state" :disabled="studio.loading" @click="studio.bootstrap()" />
        </div>
      </header>
    </template>

    <div class="studio-main">
      <div v-if="!studio.ready && studio.loading" class="boot-screen">
        <ZenLotus class="boot-lotus" breathing water />
        <div class="boot-title">Opening DreamLite2 Studio</div>
        <div class="boot-sub">Connecting to the local backend…</div>
      </div>
      <div v-else-if="!studio.ready && studio.error" class="boot-screen">
        <ZenEmpty title="Backend unavailable" icon="mdi mdi-server-network-off">
          {{ studio.error }}
          <template #actions>
            <ZenButton variant="primary" icon="mdi mdi-refresh" @click="studio.bootstrap()">Retry</ZenButton>
          </template>
        </ZenEmpty>
      </div>
      <template v-else>
        <div v-if="studio.error || studio.pollError" class="global-banner">
          <ZenIcon icon="mdi-alert-circle-outline" />
          <span>{{ studio.error || studio.pollError }}</span>
        </div>
        <component :is="activeComponent" :key="studio.tab" />
      </template>
    </div>

    <template #footer>
      <footer class="studio-taskbar">
        <div class="task-left">
          <ZenLotus class="task-lotus" />
          <span class="task-brand">ZenKit UI</span>
          <span class="task-sep" />
          <i class="mdi mdi-palette-outline" />
          <span>{{ themeName }}</span>
          <span class="task-sep" />
          <span>{{ studio.runtime.is_colab ? 'Colab' : 'Local' }}</span>
        </div>
        <div class="task-center">
          <span v-if="studio.active" class="pill ok task-job">
            <i class="mdi mdi-progress-clock" /> {{ activeLabel }}
          </span>
          <span v-else class="task-idle"><i class="mdi mdi-check-circle-outline" /> no active job</span>
        </div>
        <div class="task-right" :title="studio.paths.root">
          <i class="mdi mdi-folder-outline" />
          <span class="task-path">{{ studio.paths.root }}</span>
        </div>
      </footer>
    </template>
  </ZenView>
</template>
