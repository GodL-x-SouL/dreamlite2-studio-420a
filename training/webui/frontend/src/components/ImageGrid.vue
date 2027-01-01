<script setup lang="ts">
import { computed, ref } from 'vue'
import { ZenEmpty, ZenLightbox } from '@nynxz/zenkit-ui'

const props = withDefaults(
  defineProps<{
    items: { url: string; label?: string; path?: string }[]
    columns?: number
    emptyTitle?: string
    emptyText?: string
  }>(),
  { columns: 3, emptyTitle: 'Nothing here yet', emptyText: '' },
)

const open = ref(-1)
const lbItems = computed(() =>
  props.items.map((it) => ({
    src: it.url,
    kind: 'image' as const,
    label: it.label || it.path || 'Image',
    meta: it.path || '',
  })),
)
</script>

<template>
  <div v-if="!items.length" class="grid-empty">
    <ZenEmpty :title="emptyTitle">{{ emptyText }}</ZenEmpty>
  </div>
  <div v-else class="img-grid" :style="{ '--cols': columns }">
    <button
      v-for="(it, i) in items"
      :key="it.path || it.url || i"
      type="button"
      class="img-tile"
      :title="it.label || it.path"
      @click="open = i"
    >
      <img :src="it.url" :alt="it.label || 'preview'" loading="lazy" />
      <span v-if="it.label" class="img-cap">{{ it.label }}</span>
    </button>
  </div>
  <ZenLightbox v-if="open >= 0" v-model:index="open" :items="lbItems" @close="open = -1" />
</template>

<style scoped>
.grid-empty {
  min-height: 180px;
  display: flex;
  border: 1px dashed var(--zen-border);
  border-radius: var(--zen-radius);
  background: color-mix(in srgb, var(--zen-surface) 55%, transparent);
}
.img-grid {
  display: grid;
  grid-template-columns: repeat(var(--cols, 3), minmax(0, 1fr));
  gap: 8px;
}
.img-tile {
  position: relative;
  display: block;
  width: 100%;
  aspect-ratio: 1 / 1;
  padding: 0;
  overflow: hidden;
  border: 1px solid var(--zen-border);
  border-radius: var(--zen-radius);
  background: var(--zen-surface-2);
  cursor: pointer;
  transition:
    border-color 0.12s ease,
    transform 0.12s ease;
}
.img-tile:hover {
  border-color: var(--zen-accent);
  transform: translateY(-1px);
}
.img-tile img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.img-cap {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  padding: 12px 6px 4px;
  font-size: 10px;
  line-height: 1.25;
  text-align: left;
  color: #fff;
  background: linear-gradient(transparent, rgba(0, 0, 0, 0.78));
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
</style>
