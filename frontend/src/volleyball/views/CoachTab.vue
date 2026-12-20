<script setup lang="ts">
// What a coach would say after the match, theme by theme (serve, reception, attack, block, defence, setting,
// rhythm, physical, team): what the figures show, what to do about it, and a drill for the next training. The
// strengths apart from what is to work on. The texts come written in both languages with the results.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import ResultsGate from '../components/ResultsGate.vue'
import type { Advice, MatchInfo, Theme } from '../lib/api'
import { said } from '../lib/format'
import { useResults } from '../lib/results'

defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t, te } = useI18n()
const doc = useResults().doc
const THEMES: Theme[] = ['serve', 'reception', 'attack', 'block', 'defence', 'setting', 'rhythm', 'physical', 'team']
const ICON: Record<Theme, string> = {
  serve: '🏐',
  reception: '🤲',
  attack: '💥',
  block: '🧱',
  defence: '🛡️',
  setting: '🎯',
  rhythm: '⏱️',
  physical: '🏃',
  team: '🤝',
}
type Filter = 'all' | 'work' | 'good'
const filter = ref<Filter>('all')
const all = computed(() => doc.value?.advice || [])
const good = computed(() => all.value.filter((a) => a.good))
const work = computed(() => all.value.filter((a) => !a.good))
const shown = computed(() => (filter.value === 'good' ? good.value : filter.value === 'work' ? work.value : all.value))
/** the advice grouped by theme, the themes in the order of a rally; a theme not known yet goes last */
const groups = computed(() => {
  const by = new Map<string, Advice[]>()
  for (const a of shown.value) by.set(a.theme, [...(by.get(a.theme) || []), a])
  const order = [...THEMES, ...[...by.keys()].filter((k) => !THEMES.includes(k as Theme))]
  return order
    .filter((theme) => by.has(theme))
    .map((theme) => ({
      theme,
      // what is to work on first
      advice: [...(by.get(theme) || [])].sort((a, b) => Number(a.good) - Number(b.good)),
    }))
})
const themeName = (theme: string) =>
  te(`volleyball.coach.theme.${theme}`) ? t(`volleyball.coach.theme.${theme}`) : theme
</script>

<template>
  <ResultsGate :match="match" :info="info">
    <div class="stack big">
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.coach.title') }}</h2>
            <small>{{ t('volleyball.coach.help') }}</small>
          </div>
          <div v-if="all.length" class="seg sm">
            <button type="button" :class="{ on: filter === 'all' }" @click="filter = 'all'">
              {{ t('volleyball.coach.all') }} · {{ all.length }}
            </button>
            <button type="button" :class="{ on: filter === 'work' }" @click="filter = 'work'">
              {{ t('volleyball.coach.work') }} · {{ work.length }}
            </button>
            <button type="button" :class="{ on: filter === 'good' }" @click="filter = 'good'">
              {{ t('volleyball.coach.good') }} · {{ good.length }}
            </button>
          </div>
        </header>
        <p v-if="!all.length" class="notice">{{ t('volleyball.coach.none') }}</p>
        <p v-else-if="!shown.length" class="muted">{{ t('volleyball.coach.noneShown') }}</p>
      </section>

      <section v-for="group in groups" :key="group.theme" class="stack">
        <h2 class="theme">
          <span aria-hidden="true">{{ ICON[group.theme as Theme] || '•' }}</span> {{ themeName(group.theme) }}
        </h2>
        <div class="cards">
          <article v-for="a in group.advice" :key="a.id" class="panel advice" :class="{ good: a.good }">
            <span class="badge" :class="a.good ? 'done' : 'processing'">
              {{ t(a.good ? 'volleyball.coach.strength' : 'volleyball.coach.toWork') }}
            </span>
            <p class="finding">{{ said(a.finding) }}</p>
            <p class="what">{{ said(a.advice) }}</p>
            <div v-if="a.drill && said(a.drill)" class="drill">
              <small>{{ t('volleyball.coach.drill') }}</small>
              <p>{{ said(a.drill) }}</p>
            </div>
          </article>
        </div>
      </section>

      <p v-if="all.length" class="small muted">{{ t('volleyball.coach.note') }}</p>
    </div>
  </ResultsGate>
</template>

<style scoped>
.theme {
  display: flex;
  align-items: center;
  gap: 8px;
}
.advice {
  border-left: 3px solid var(--orange);
  gap: 10px;
}
.advice.good {
  border-left-color: var(--accent-2);
}
.advice .badge {
  justify-self: start;
}
.finding {
  font-weight: 600;
  font-size: 15px;
}
.what {
  color: var(--muted);
}
.drill {
  display: grid;
  gap: 3px;
  padding: 10px 12px;
  border-radius: var(--radius);
  background: var(--panel-2);
  border: 1px solid var(--line);
  font-size: 14px;
}
.drill small {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 11px;
  font-weight: 700;
  color: var(--accent);
}
</style>
