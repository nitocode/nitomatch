<script setup lang="ts">
// The tabs of a match page, the same for every sport. A tab with `to` is a link (its address can be shared),
// one without is a button and the page hears `pick`.
import type { RouteLocationRaw } from 'vue-router'

defineProps<{
  tabs: { id: string; label: string; to?: RouteLocationRaw; count?: number | null }[]
  active: string
  label?: string
}>()
defineEmits<{ pick: [id: string] }>()
</script>

<template>
  <nav class="match-tabs" role="tablist" :aria-label="label">
    <template v-for="x in tabs" :key="x.id">
      <RouterLink v-if="x.to" :to="x.to" role="tab" :aria-selected="x.id === active" :class="{ on: x.id === active }">
        {{ x.label }}<span v-if="x.count" class="count">{{ x.count }}</span>
      </RouterLink>
      <button
        v-else
        type="button"
        role="tab"
        :aria-selected="x.id === active"
        :class="{ on: x.id === active }"
        @click="$emit('pick', x.id)"
      >
        {{ x.label }}<span v-if="x.count" class="count">{{ x.count }}</span>
      </button>
    </template>
  </nav>
</template>

<style scoped>
.match-tabs {
  display: flex;
  gap: 4px;
  overflow-x: auto;
  scrollbar-width: none;
  border-bottom: 1px solid var(--line);
}
.match-tabs a,
.match-tabs button {
  background: none;
  border: 0;
  border-bottom: 2px solid transparent;
  color: var(--muted);
  font: inherit;
  font-weight: 600;
  font-size: 14px;
  padding: 9px 14px;
  cursor: pointer;
  white-space: nowrap;
}
.match-tabs a:hover,
.match-tabs button:hover {
  color: var(--text);
}
.match-tabs .on {
  color: var(--accent);
  border-bottom-color: var(--accent);
}
.count {
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 99px;
  font-size: 11px;
  background: rgba(255, 176, 32, 0.16);
  color: var(--orange);
}
</style>
