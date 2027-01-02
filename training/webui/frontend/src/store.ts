import { reactive, watch } from 'vue'
import { api, post } from './api'
import {
  defaultExportForm,
  defaultInferenceForm,
  defaultMergeForm,
  defaultTrainForm,
  defaultWorkspaceForm,
} from './presets'

const STORAGE_KEY = 'dreamlite2-studio-context-v1'

function readSavedState(): any {
  if (typeof window === 'undefined') return {}
  try {
    return JSON.parse(window.localStorage.getItem(STORAGE_KEY) || '{}') || {}
  } catch {
    return {}
  }
}

const savedState = readSavedState()

export interface JobState {
  id?: string
  kind?: string
  name?: string
  running?: boolean
  returncode?: number | null
  elapsed?: number
  log_path?: string
  started?: number
}

const emptyPaths = {
  root: '/content/drive/MyDrive/DreamLite2-Training',
  dreamlite_repo: '/content/DreamLite2',
  base_checkpoint: '/content/DreamLite2/models/DreamLite2-base',
  mobile_checkpoint: '/content/DreamLite2/models/DreamLite2-mobile',
  dataset_dir: '/content/drive/MyDrive/DreamLite2-Training/dataset',
  adapter_dir: '/content/drive/MyDrive/DreamLite2-Training/adapters/run1',
  cache_dir: '/content/drive/MyDrive/DreamLite2-Training/cache',
  sample_dir: '/content/drive/MyDrive/DreamLite2-Training/samples',
  merged_base_dir: '/content/drive/MyDrive/DreamLite2-Training/merged/base-lora',
  merged_mobile_dir: '/content/drive/MyDrive/DreamLite2-Training/merged/mobile-lora',
  android_dir: '/content/drive/MyDrive/DreamLite2-Training/android',
  android_base_bundle: '/content/drive/MyDrive/DreamLite2-Training/android/base/DreamLite2-android-model-v1.bin',
  inference_dir: '/content/drive/MyDrive/DreamLite2-Training/inference',
  logs_dir: '/content/drive/MyDrive/DreamLite2-Training/logs',
}

export const studio = reactive({
  ready: false,
  error: '',
  loading: false,
  tab: savedState.tab || 'workspace',
  themeId: 'midnight',
  themeMode: 'dark',
  paths: { ...emptyPaths, ...(savedState.paths || {}) },
  forms: {
    train: { ...defaultTrainForm, ...(savedState.forms?.train || {}) },
    inference: { ...defaultInferenceForm, ...(savedState.forms?.inference || {}) },
    merge: { ...defaultMergeForm, ...(savedState.forms?.merge || {}) },
    export: { ...defaultExportForm, ...(savedState.forms?.export || {}) },
  },
  workspace: { ...defaultWorkspaceForm, ...(savedState.workspace || {}) },
  runtime: {
    gpu: { available: false, name: 'CPU', vram: '', torch: '' },
    drive_mounted: false,
    is_colab: false,
    repo_root: '',
    app_dir: '',
  },
  active: null as JobState | null,
  jobs: {} as Record<string, JobState | null>,
  logs: {} as Record<string, string>,
  metrics: [] as any[],
  samples: [] as any[],
  sampleInfo: '',
  inferenceRecent: [] as any[],
  pollError: '',

  async bootstrap() {
    studio.loading = true
    studio.error = ''
    try {
      const data = await api('/api/bootstrap')
      if (!studio.ready) {
        const defaults = { ...emptyPaths, ...(data.defaults || {}) }
        if (savedState.paths) {
          for (const [key, value] of Object.entries(defaults)) {
            if (!(studio.paths as any)[key]) (studio.paths as any)[key] = value
          }
        } else {
          Object.assign(studio.paths, defaults)
        }
      }
      studio.runtime = data.runtime
      studio.ready = true
      await studio.poll()
    } catch (e: any) {
      studio.error = e?.message || String(e)
    } finally {
      studio.loading = false
    }
  },

  async poll() {
    if (!studio.ready) return
    try {
      const q = new URLSearchParams({
        train_output: studio.paths.adapter_dir,
        sample_dir: studio.paths.sample_dir,
        inference_dir: studio.paths.inference_dir,
      })
      const data = await api(`/api/status?${q.toString()}`)
      studio.active = data.active
      studio.jobs = data.jobs || {}
      studio.logs = data.logs || {}
      studio.metrics = data.metrics || []
      studio.samples = data.samples || []
      studio.sampleInfo = data.sample_info || ''
      studio.inferenceRecent = data.inference_recent || []
      studio.runtime = data.runtime || studio.runtime
      studio.pollError = ''
    } catch (e: any) {
      studio.pollError = e?.message || String(e)
    }
  },

  async applyRoot() {
    const data = await post('/api/workspace/apply-root', { root: studio.paths.root })
    const keys = [
      'dataset_dir',
      'adapter_dir',
      'cache_dir',
      'sample_dir',
      'merged_base_dir',
      'merged_mobile_dir',
      'android_dir',
      'android_base_bundle',
      'inference_dir',
      'logs_dir',
    ]
    keys.forEach((k, i) => {
      if (data.subpaths && data.subpaths[i] != null) (studio.paths as any)[k] = data.subpaths[i]
    })
    return data
  },

  async prepare() {
    return post('/api/workspace/prepare', { paths: { ...studio.paths } })
  },

  async validate() {
    return post('/api/workspace/validate', { paths: { ...studio.paths } })
  },

  async mountDrive() {
    return post('/api/workspace/mount-drive', {})
  },

  async inspectDataset(mode: string) {
    return post('/api/dataset/inspect', { path: studio.paths.dataset_dir, mode })
  },

  async stopJob() {
    return post('/api/jobs/stop', {})
  },
})

if (typeof window !== 'undefined') {
  watch(
    () => ({ tab: studio.tab, paths: studio.paths, forms: studio.forms, workspace: studio.workspace }),
    (state) => {
      try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
      } catch {
        // Private mode or quota limits: tab state still lives in memory.
      }
    },
    { deep: true },
  )
}
