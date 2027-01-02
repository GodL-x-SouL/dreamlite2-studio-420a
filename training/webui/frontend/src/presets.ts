export type ModelKind = 'base' | 'mobile'

export const MODEL_OPTIONS = [
  { value: 'base', label: 'Base · 20-step CFG' },
  { value: 'mobile', label: 'Mobile · 4-step CFG-free' },
]

export const MODEL_LABELS: Record<ModelKind, string> = {
  base: 'Base',
  mobile: 'Mobile',
}

export const MODEL_DEFAULTS = {
  base: {
    train: {
      lr: 0.00005,
      max_steps: 2000,
      cfg_dropout: 0.1,
      sample_steps: 20,
      sample_guidance: 7.5,
      sample_cfg_free: false,
    },
    inference: {
      pipeline_kind: 'base',
      steps: 20,
      guidance: 7.5,
      text_guidance: 4.0,
      image_guidance: 1.5,
    },
    merge: {
      scale: 1.0,
      dtype: 'bf16',
      mode: 'bundle',
    },
  },
  mobile: {
    train: {
      lr: 0.000015,
      max_steps: 600,
      cfg_dropout: 0.0,
      sample_steps: 4,
      sample_guidance: 1.0,
      sample_cfg_free: true,
    },
    inference: {
      pipeline_kind: 'mobile',
      steps: 4,
      guidance: 1.0,
      text_guidance: 4.0,
      image_guidance: 1.5,
    },
    merge: {
      scale: 1.0,
      dtype: 'bf16',
      mode: 'bundle',
    },
  },
} as const

export const DEFAULT_SAMPLE_PROMPTS =
  'Close-up portrait of an Indian woman with natural skin texture, clear eyes and a soft smile, window light, 85mm lens.\nFull-body photograph of an Indian man standing naturally, hands and feet visible, natural proportions, 35mm lens.\nClose-up of an Indian couple laughing together, natural teeth and eyes visible, warm light, 50mm lens.'

export const defaultTrainForm = {
  model_kind: 'base' as ModelKind,
  checkpoint: '',
  mode: 'generate',
  image_fit: 'pad',
  default_prompt: '',
  resolution: 1024,
  rank: 16,
  alpha: 0,
  dropout: 0.0,
  target_preset: 'attn_ffn',
  lr: 0.00005,
  weight_decay: 0.0001,
  max_steps: 2000,
  batch_size: 1,
  grad_accum: 4,
  dtype: 'auto',
  sigma_sampling: 'logit_normal',
  cfg_dropout: 0.1,
  save_every: 250,
  log_every: 10,
  seed: 42,
  resume_adapter: '',
  rebuild_cache: false,
  no_gradient_checkpointing: false,
  sample_every: 250,
  sample_steps: 20,
  sample_guidance: 7.5,
  sample_seed: 42,
  sample_cfg_free: false,
  sample_prompts: DEFAULT_SAMPLE_PROMPTS,
  sample_prompts_auto: '',
}

export const defaultInferenceForm = {
  model_kind: 'mobile' as ModelKind,
  model_path: '',
  pipeline_kind: 'mobile',
  dtype: 'auto',
  steps: 4,
  adapter_path: '',
  scale: 1.0,
  merged_cache_dir: '',
  prompt:
    'Close-up portrait of an Indian woman with natural skin texture, clear brown eyes and a gentle smile showing natural teeth, soft window light, 85mm lens, sharp detail.',
  negative_prompt: '',
  width: 1024,
  height: 1024,
  guidance: 1.0,
  text_guidance: 4.0,
  image_guidance: 1.5,
  seed: 42,
  count: 1,
  output_dir: '',
}

export const defaultMergeForm = {
  model_kind: 'mobile' as ModelKind,
  checkpoint: '',
  adapter: '',
  output: '',
  scale: 1.0,
  dtype: 'bf16',
  mode: 'bundle',
  overwrite: true,
}

export const defaultExportForm = {
  model_kind: 'mobile' as ModelKind,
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
}

export const defaultWorkspaceForm = {
  dsMode: 'generate',
}
