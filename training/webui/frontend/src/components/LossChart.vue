<script setup lang="ts">
import { computed } from 'vue'
import { ZenEmpty } from '@nynxz/zenkit-ui'

const props = defineProps<{ metrics: any[] }>()

const W = 640
const H = 190
const PAD = { l: 42, r: 12, t: 14, b: 22 }

const valid = computed(() =>
  (props.metrics || []).filter((m) => Number.isFinite(Number(m.loss))),
)

const stats = computed(() => {
  const rows = valid.value
  if (!rows.length) return null
  const losses = rows.map((r) => Number(r.loss))
  const last = rows[rows.length - 1]
  const first = rows[0]
  return {
    count: rows.length,
    first: losses[0],
    last: Number(last.loss),
    best: Math.min(...losses),
    step: Number(last.step || rows.length),
    maxSteps: Number(last.max_steps || 0),
    elapsed: Number(last.elapsed || 0),
    drop: losses[0] - Number(last.loss),
    firstStep: Number(first.step || 1),
  }
})

const geometry = computed(() => {
  const rows = valid.value
  if (!rows.length) return null
  const losses = rows.map((r) => Number(r.loss))
  const steps = rows.map((r, i) => Number(r.step ?? i + 1))
  let min = Math.min(...losses)
  let max = Math.max(...losses)
  if (max - min < 1e-6) {
    max = max + 0.05
    min = Math.max(0, min - 0.05)
  }
  const padY = (max - min) * 0.12
  min = Math.max(0, min - padY)
  max = max + padY
  const minStep = Math.min(...steps)
  const maxStep = Math.max(...steps, Number(rows[rows.length - 1]?.max_steps || 0) || max)
  const spanX = Math.max(1, maxStep - minStep)
  const iw = W - PAD.l - PAD.r
  const ih = H - PAD.t - PAD.b
  const x = (s: number) => PAD.l + ((s - minStep) / spanX) * iw
  const y = (l: number) => PAD.t + (1 - (l - min) / (max - min)) * ih
  const pts = rows.map((r, i) => [x(steps[i]), y(losses[i])] as const)
  const line = pts.map(([px, py], i) => `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`).join(' ')
  const area = `${line} L${pts[pts.length - 1][0].toFixed(1)},${H - PAD.b} L${pts[0][0].toFixed(1)},${H - PAD.b} Z`
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => ({
    y: PAD.t + f * ih,
    value: max - f * (max - min),
  }))
  const xTicks = [0, 0.5, 1].map((f) => ({
    x: PAD.l + f * iw,
    value: Math.round(minStep + f * spanX),
  }))
  return { line, area, pts, yTicks, xTicks, last: pts[pts.length - 1] }
})
</script>

<template>
  <div v-if="!stats || !geometry" class="chart-empty">
    <ZenEmpty title="No metrics yet" icon="mdi mdi-chart-line">Loss will stream here as training logs steps.</ZenEmpty>
  </div>
  <div v-else class="loss-wrap">
    <div class="loss-head">
      <div class="loss-stat">
        <span class="k">loss</span>
        <span class="v accent">{{ stats.last.toFixed(4) }}</span>
      </div>
      <div class="loss-stat">
        <span class="k">best</span>
        <span class="v">{{ stats.best.toFixed(4) }}</span>
      </div>
      <div class="loss-stat">
        <span class="k">delta</span>
        <span class="v" :class="stats.drop >= 0 ? 'ok' : 'warn'">{{ stats.drop >= 0 ? '−' : '+' }}{{ Math.abs(stats.drop).toFixed(4) }}</span>
      </div>
      <div class="loss-stat">
        <span class="k">step</span>
        <span class="v">{{ stats.step }}<span v-if="stats.maxSteps"> / {{ stats.maxSteps }}</span></span>
      </div>
      <div class="loss-stat">
        <span class="k">elapsed</span>
        <span class="v">{{ Math.round(stats.elapsed) }}s</span>
      </div>
    </div>
    <div class="loss-hint">Flow-matching MSE is noise-dominated; a flat-looking curve is normal. Judge progress with preview samples against a baseline.</div>
    <svg class="loss-svg" :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" role="img" aria-label="Training loss">
      <defs>
        <linearGradient id="lossFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--zen-accent)" stop-opacity="0.28" />
          <stop offset="100%" stop-color="var(--zen-accent)" stop-opacity="0" />
        </linearGradient>
      </defs>
      <g class="grid">
        <line v-for="t in geometry.yTicks" :key="'y' + t.y" :x1="PAD.l" :x2="W - PAD.r" :y1="t.y" :y2="t.y" />
        <line v-for="t in geometry.xTicks" :key="'x' + t.x" :x1="t.x" :x2="t.x" :y1="PAD.t" :y2="H - PAD.b" />
      </g>
      <g class="labels">
        <text v-for="t in geometry.yTicks" :key="'yl' + t.y" :x="PAD.l - 6" :y="t.y + 3" text-anchor="end">{{ t.value.toFixed(3) }}</text>
        <text v-for="t in geometry.xTicks" :key="'xl' + t.x" :x="t.x" :y="H - 6" text-anchor="middle">{{ t.value }}</text>
      </g>
      <path :d="geometry.area" fill="url(#lossFill)" />
      <path :d="geometry.line" class="loss-line" />
      <circle :cx="geometry.last[0]" :cy="geometry.last[1]" r="3.2" class="loss-dot" />
    </svg>
  </div>
</template>

<style scoped>
.chart-empty {
  min-height: 170px;
  display: flex;
  border: 1px dashed var(--zen-border);
  border-radius: var(--zen-radius);
  background: color-mix(in srgb, var(--zen-surface) 55%, transparent);
}
.loss-wrap {
  border: 1px solid var(--zen-border);
  border-radius: var(--zen-radius);
  background: color-mix(in srgb, var(--zen-surface) 82%, transparent);
  overflow: hidden;
}
.loss-head {
  display: flex;
  flex-wrap: wrap;
  gap: 18px;
  padding: 9px 12px;
  border-bottom: 1px solid var(--zen-border);
}
.loss-stat {
  display: flex;
  align-items: baseline;
  gap: 6px;
}
.loss-stat .k {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--zen-muted);
}
.loss-stat .v {
  font-family: var(--zen-mono);
  font-size: 12px;
  color: var(--zen-text);
}
.loss-stat .v.accent {
  color: var(--zen-accent);
  font-weight: 700;
}
.loss-stat .v.ok {
  color: var(--zen-ok);
}
.loss-stat .v.warn {
  color: var(--zen-warn);
}
.loss-hint {
  padding: 7px 12px 0;
  font-size: 11px;
  line-height: 1.35;
  color: var(--zen-muted);
}
.loss-svg {
  display: block;
  width: 100%;
  height: 190px;
}
.grid line {
  stroke: var(--zen-border);
  stroke-width: 1;
  opacity: 0.55;
  vector-effect: non-scaling-stroke;
}
.labels text {
  fill: var(--zen-muted);
  font-family: var(--zen-mono);
  font-size: 9px;
}
.loss-line {
  fill: none;
  stroke: var(--zen-accent);
  stroke-width: 2;
  stroke-linejoin: round;
  stroke-linecap: round;
  vector-effect: non-scaling-stroke;
}
.loss-dot {
  fill: var(--zen-accent);
  stroke: var(--zen-bg);
  stroke-width: 1.5;
  vector-effect: non-scaling-stroke;
}
</style>
