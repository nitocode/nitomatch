<script setup lang="ts">
// The owner's corrections of the actions, in the order of the match: what each one says, whether the actions have
// it (computed with it, waiting to be computed, or impossible to apply and why), the video at its moment, and a
// cross to take it back.
import { useI18n } from 'vue-i18n'
import ReviewRow from '../../components/match/ReviewRow.vue'
import { describe, ICON, whyNot, type CorrectionState } from '../lib/corrections'
import { clock } from '../lib/format'

const props = defineProps<{
  corrections: CorrectionState[]
  teams: { id: string; name: string | null }[]
  busy?: boolean
  fill?: boolean
}>()
const emit = defineEmits<{ seek: [t: number]; remove: [index: number] }>()
const { t } = useI18n()
const teamName = (id: string | null | undefined) => props.teams.find((x) => x.id === id)?.name || id || ''
const mark = (c: CorrectionState) => (c.state === 'applied' ? 'reviewed' : c.state)
const title = (c: CorrectionState) => (c.state === 'failed' ? whyNot(c, t) : t(`football.fix.state.${c.state}`))
</script>

<template>
  <ol class="corrections" :class="{ fill }">
    <ReviewRow
      v-for="(c, i) in corrections"
      :key="`${c.t}-${c.kind}-${i}`"
      :time="clock(c.t)"
      :icon="ICON[c.kind === 'none' ? 'none' : c.kind]"
      :mark="mark(c)"
      :mark-title="title(c)"
      @go="emit('seek', c.t)"
    >
      {{ describe(c, t, teamName) }}
      <small v-if="c.state === 'failed'" class="why"> · {{ whyNot(c, t) }}</small>
      <template #after>
        <button
          type="button"
          class="drop"
          :disabled="busy"
          :title="t('review.undo')"
          :aria-label="t('review.undo')"
          @click="emit('remove', i)"
        >
          ✕
        </button>
      </template>
    </ReviewRow>
    <li v-if="!corrections.length" class="muted empty">{{ t('football.fix.none') }}</li>
  </ol>
</template>

<style scoped>
.corrections {
  list-style: none;
  margin: 0;
  padding: 0;
  overflow-y: auto;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 2px;
  align-content: start;
  min-height: 0;
}
.corrections.fill {
  height: 100%;
}
.why {
  color: var(--danger);
}
.drop {
  flex: none;
  width: 34px;
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  color: var(--muted);
  cursor: pointer;
}
.drop:hover {
  color: var(--danger);
  background: rgba(255, 92, 92, 0.12);
}
.empty {
  padding: 8px;
}
</style>
