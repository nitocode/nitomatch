<script setup lang="ts">
// The head of a match page, the same for every sport: the way back, where the match stands, its name, and on the
// right what can be done from here (the default slot).
import type { RouteLocationRaw } from 'vue-router'

defineProps<{ back: RouteLocationRaw; backLabel: string; kicker?: string; title: string }>()
</script>

<template>
  <div class="match-head">
    <RouterLink :to="back" class="btn ghost sm">← {{ backLabel }}</RouterLink>
    <div class="title-wrap">
      <div class="kicker">{{ kicker }}</div>
      <h1 class="title" :title="title">{{ title }}</h1>
      <small v-if="$slots.sub" class="muted"><slot name="sub" /></small>
    </div>
    <slot />
  </div>
</template>

<style scoped>
.match-head {
  display: flex;
  align-items: center;
  gap: 14px;
}
.title-wrap {
  min-width: 0;
  flex: 1;
}
.title {
  font-size: 22px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
@media (max-width: 760px) {
  .title {
    font-size: 19px;
  }
}
</style>
