<script setup lang="ts">
// What each player should work on (and what works), from the figures against the chosen level
// (knowledge/table_tennis/coaching.yaml): what was measured, the advice, an exercise for the next practice.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { LEVELS, type Level, type Match, type Settings } from '../lib/api'

defineProps<{ match: Match; editable: boolean }>()
const emit = defineEmits<{ correct: [changes: Pick<Settings, 'level'>] }>()
const { t, locale } = useI18n()
const lang = computed(() => (locale.value === 'en' ? 'en' : 'fr'))
const setLevel = (ev: Event) => emit('correct', { level: (ev.target as HTMLSelectElement).value as Level })
</script>

<template>
  <div class="stack big">
    <section class="panel">
      <div class="spread">
        <small>{{ t('tt.coach.help') }}</small>
        <label class="field inline">
          {{ t('tt.setup.level') }}
          <select :value="match.level" :disabled="!editable" @change="setLevel">
            <option v-for="l in LEVELS" :key="l" :value="l">{{ t(`tt.levels.${l}`) }}</option>
          </select>
        </label>
      </div>
    </section>
    <div class="sides">
      <section v-for="side in ['0', '1'] as const" :key="side" class="panel">
        <h2 class="named"><i class="key" :class="`s${side}`"></i>{{ match.names[Number(side)] }}</h2>
        <p v-if="!match.advice[side].length" class="muted">{{ t('tt.coach.none') }}</p>
        <article v-for="a in match.advice[side]" :key="a.id" class="advice" :class="a.kind">
          <div class="row">
            <span class="badge" :class="a.kind === 'work' ? 'queued' : 'done'">{{ t(`tt.coach.${a.kind}`) }}</span>
            <small>{{ t(`tt.coach.phase.${a.phase}`) }}</small>
          </div>
          <p class="finding">{{ a[lang].finding }}</p>
          <p>{{ a[lang].advice }}</p>
          <p v-if="a[lang].drill" class="drill">
            <b>{{ t('tt.coach.drill') }}</b> {{ a[lang].drill }}
          </p>
        </article>
      </section>
    </div>
    <small>{{ t('tt.coach.source') }}</small>
  </div>
</template>

<style scoped>
.sides {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr));
  align-items: start;
}
.advice {
  border: 1px solid var(--line);
  border-left: 3px solid var(--orange);
  border-radius: var(--radius);
  padding: 10px 12px;
  display: grid;
  gap: 6px;
  justify-items: start;
}
.advice.strength {
  border-left-color: var(--accent-2);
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
