<script setup lang="ts">
import { nextTick, ref, watch } from 'vue'
import { ZenIconButton } from '@nynxz/zenkit-ui'

const props = withDefaults(
  defineProps<{ title?: string; log?: string; emptyText?: string; minHeight?: string }>(),
  { title: 'Log', emptyText: 'No log output yet.', minHeight: '180px' },
)
const pre = ref<HTMLElement | null>(null)
const pinned = ref(true)

function scrollBottom() {
  if (!pinned.value || !pre.value) return
  pre.value.scrollTop = pre.value.scrollHeight
}
watch(
  () => props.log,
  () => nextTick(scrollBottom),
)
function copy() {
  if (props.log) navigator.clipboard?.writeText(props.log).catch(() => {})
}
</script>

<template>
  <div class="log-console">
    <div class="log-head">
      <span class="log-title"><i class="mdi mdi-console-line" />{{ title }}</span>
      <span class="log-grow" />
      <ZenIconButton icon="mdi-content-copy" title="Copy log" size="sm" @click="copy" />
    </div>
    <pre ref="pre" class="log-pre" :style="{ minHeight }" @scroll="pinned = (pre?.scrollHeight || 0) - (pre?.scrollTop || 0) - (pre?.clientHeight || 0) < 24">{{ log || emptyText }}</pre>
  </div>
</template>

<style scoped>
.log-console {
  border: 1px solid var(--zen-border);
  border-radius: var(--zen-radius);
  background: color-mix(in srgb, var(--zen-bg) 72%, var(--zen-surface));
  overflow: hidden;
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.log-head {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 3px 6px 3px 10px;
  border-bottom: 1px solid var(--zen-border);
  background: var(--zen-surface);
}
.log-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--zen-muted);
}
.log-title .mdi {
  font-size: 13px;
  color: var(--zen-accent);
}
.log-grow {
  flex: 1;
}
.log-pre {
  margin: 0;
  padding: 10px 12px;
  max-height: 340px;
  overflow: auto;
  font-family: var(--zen-mono);
  font-size: 11px;
  line-height: 1.5;
  color: var(--zen-text);
  white-space: pre-wrap;
  word-break: break-word;
}
</style>
