<script setup lang="ts">
// What each player should work on (and what works), from the figures against the chosen level
// (knowledge/tennis/coaching.yaml): what was measured, the advice, an exercise for the next practice.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { LEVELS, type Level, type Match, type Settings } from '../lib/api'

const props = defineProps<{ match: Match }>()
const emit = defineEmits<{ correct: [changes: Partial<Settings>] }>()
const { t, locale } = useI18n()
const lang = computed(() => (locale.value === 'en' ? 'en' : 'fr'))
const names = computed(() => props.match.names)
function setLevel(ev: Event) {
  emit('correct', { level: (ev.target as HTMLSelectElement).value as Level })
}
</script>

<template>
  <div class="stack big">
    <section class="panel">
      <div class="spread">
        <small>{{ t('tennis.coach.help') }}</small>
        <label class="field inline">
          {{ t('tennis.setup.level') }}
          <select :value="match.level" @change="setLevel">
            <option v-for="l in LEVELS" :key="l" :value="l">{{ t(`tennis.levels.${l}`) }}</option>
          </select>
        </label>
      </div>
    </section>
    <div class="two">
      <section v-for="side in ['0', '1'] as const" :key="side" class="panel">
        <h2>{{ names[Number(side)] }}</h2>
        <p v-if="!match.advice[side].length" class="muted">{{ t('tennis.coach.none') }}</p>
        <article v-for="a in match.advice[side]" :key="a.id" class="advice" :class="a.kind">
          <span class="badge" :class="a.kind === 'work' ? 'queued' : 'done'">{{ t(`tennis.coach.${a.kind}`) }}</span>
          <p class="finding">{{ a[lang].finding }}</p>
          <p>{{ a[lang].advice }}</p>
          <p class="drill">
            <b>{{ t('tennis.coach.drill') }}</b> {{ a[lang].drill }}
          </p>
        </article>
      </section>
    </div>
  </div>
</template>

<style scoped>
.advice {
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 10px 12px;
  display: grid;
  gap: 6px;
  justify-items: start;
}
.advice.strength {
  border-color: rgba(92, 242, 166, 0.4);
}
.finding {
  font-weight: 700;
}
.drill {
  color: var(--muted);
}
.inline {
  display: flex;
  gap: 8px;
  align-items: center;
}
</style>
