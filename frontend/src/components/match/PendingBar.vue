<script setup lang="ts">
// What the owner changed and the results do not have yet, the same for every sport: how many changes, about how
// long computing them again takes, and the button. While it computes: how far it is. The button keeps its width,
// whatever it says.
import { useI18n } from 'vue-i18n'
import { about } from '../../lib/review'

defineProps<{
  /** changes the results do not have yet */
  count: number
  /** about how long computing takes on this PC, when it was measured */
  seconds?: number | null
  running?: boolean
  /** 0..1 while it runs, when known */
  progress?: number | null
  error?: string
  /** said once it is done ("computed in 5 s") */
  done?: string
  /** said while it runs (what it waits for) */
  note?: string
  /** why the changes cannot be computed now (something else runs): the button waits */
  blocked?: string
}>()
defineEmits<{ apply: [] }>()
const { t } = useI18n()
</script>

<template>
  <div
    v-if="count || running || error || done"
    class="pending-bar"
    :class="{ waiting: count > 0 && !running }"
    role="status"
  >
    <div class="say">
      <b v-if="running">{{ t('review.running') }}</b>
      <b v-else-if="count">{{ t('review.pending', count) }}</b>
      <span v-else-if="done" class="ok">✓ {{ done }}</span>
      <small v-if="!running && count" class="muted">
        <slot name="hint">{{ seconds ? t('review.about', { time: about(seconds) }) : t('review.quick') }}</slot>
      </small>
      <small v-if="running && note" class="muted">{{ note }}</small>
      <small v-if="!running && count && blocked" class="muted">{{ blocked }}</small>
      <small v-if="error" class="err">{{ error }}</small>
    </div>
    <button type="button" class="btn primary apply" :disabled="running || !count || !!blocked" @click="$emit('apply')">
      {{ running ? t('review.computing') : t('review.recompute') }}
    </button>
    <div v-if="running" class="progress thin bar">
      <div :style="{ width: `${Math.max(4, Math.round((progress ?? 0) * 100))}%` }"></div>
    </div>
  </div>
</template>

<style scoped>
.pending-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px 12px;
  padding: 10px 12px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--bg-2);
}
.pending-bar.waiting {
  border-color: rgba(255, 176, 32, 0.55);
  background: rgba(255, 176, 32, 0.08);
}
.say {
  flex: 1;
  min-width: 150px;
  display: grid;
  gap: 2px;
}
.ok {
  color: var(--accent-2);
  font-weight: 600;
}
.err {
  color: var(--danger);
}
.apply {
  min-width: 132px;
}
.bar {
  flex-basis: 100%;
}
</style>
