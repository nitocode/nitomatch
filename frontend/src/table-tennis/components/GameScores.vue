<script setup lang="ts">
// The final score of the games, given again when one was read wrong: a player remembers it better than the video shows
// it. The engine then looks for the points that lead there.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Match } from '../lib/api'
import { endsAt } from '../lib/play'

const props = defineProps<{ match: Match }>()
const emit = defineEmits<{ correct: [scores: [number, number][]] }>()
const { t } = useI18n()

/** the games finished on the video, and the one that was still played when it stopped */
const read = computed<[number, number][]>(() => {
  const { history, points } = props.match.score
  const all = points[0] + points[1] ? [...history, points] : history
  return all.map((g) => [g[0], g[1]])
})
const given = computed(() => props.match.settings.game_scores ?? [])
/** the games played before the video starts */
const before = computed(() => {
  const games = props.match.settings.score_start?.games ?? [0, 0]
  return games[0] + games[1]
})
const form = ref<[number, number][]>([])
watch(read, (g) => (form.value = g.map((p) => [...p] as [number, number])), { immediate: true })

const changed = (i: number) => form.value[i].some((n, k) => n !== read.value[i]?.[k])
const last = computed(() => form.value.reduce((found, _, i) => (changed(i) ? i : found), -1))
const wrong = (i: number) => i <= last.value && !endsAt(form.value[i], props.match.scoring.points)
const bad = computed(() => form.value.some((_, i) => wrong(i)))
/** the games before the one changed are right as they are */
const save = () =>
  emit(
    'correct',
    form.value.slice(0, Math.max(last.value + 1, given.value.length)).map((p) => [...p] as [number, number]),
  )
</script>

<template>
  <form v-if="read.length" class="games" @submit.prevent="save">
    <small class="why">{{ t('tt.points.games.help') }}</small>
    <fieldset v-for="(g, i) in form" :key="i" :class="{ wrong: wrong(i), given: i < given.length }">
      <legend>{{ t('tt.live.game', { n: before + i + 1 }) }}</legend>
      <input
        v-for="k in [0, 1]"
        :key="k"
        v-model.number="g[k]"
        type="number"
        min="0"
        max="60"
        inputmode="numeric"
        :aria-label="t('tt.points.games.of', { name: match.names[k], n: before + i + 1 })"
        :aria-invalid="wrong(i)"
      />
    </fieldset>
    <button v-if="last >= 0" type="submit" class="btn sm primary" :disabled="bad">
      {{ t('tt.points.games.save') }}
    </button>
    <button v-if="given.length" type="button" class="btn sm ghost" @click="emit('correct', [])">
      {{ t('tt.points.games.auto') }}
    </button>
    <small v-if="bad" class="warn" role="alert">{{
      t('tt.points.games.wrong', { points: match.scoring.points })
    }}</small>
  </form>
</template>

<style scoped>
.games {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 12px;
  align-items: end;
}
.why {
  flex-basis: 100%;
}
fieldset {
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 2px 8px 6px;
  margin: 0;
  display: flex;
  gap: 6px;
}
fieldset.given {
  border-color: var(--accent);
}
fieldset.wrong {
  border-color: var(--orange);
}
legend {
  font-size: 12px;
  color: var(--muted);
  padding: 0 4px;
}
input {
  width: 58px;
  text-align: center;
  font-variant-numeric: tabular-nums;
}
input:first-of-type {
  color: var(--side-0);
}
input:last-of-type {
  color: var(--side-1);
}
.warn {
  color: var(--orange);
}
</style>
