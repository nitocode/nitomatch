<script setup lang="ts">
// What the owner already knows, all optional: the final score, the moments of the goals (a match sheet, the
// venue's app...), when the play starts and ends in the video. Written in the match file (`known`); the analysis
// takes them before what it guesses.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type MatchInfo } from '../lib/api'
import { clock } from '../lib/format'

const props = defineProps<{ match: string; info: MatchInfo; busy?: boolean }>()
const emit = defineEmits<{ saved: [info: MatchInfo] }>()
const { t } = useI18n()
const teams = computed(() => props.info.teams)
const known = props.info.known || { score: null, goals: [], start: null, end: null }
const score = ref<Record<string, number | ''>>(
  Object.fromEntries(teams.value.map((x) => [x.id, known.score?.[x.id] ?? ''])),
)
const goals = ref(
  known.goals.map((g) => ({ t: g.t == null ? '' : clock(g.t), team: g.team || '', scorer: g.scorer || '' })),
)
const play = ref({
  start: known.start == null ? '' : clock(known.start),
  end: known.end == null ? '' : clock(known.end),
})
const error = ref('')
const saved = ref(false)
const saving = ref(false)
const open = ref(!!(known.score || known.goals.length || known.start != null || known.end != null))

const rosterOf = (team: string) => props.info.roster.filter((p) => !team || p.team === team).map((p) => p.name)
function add() {
  goals.value.push({ t: '', team: '', scorer: '' })
  saved.value = false
}
function remove(k: number) {
  goals.value.splice(k, 1)
  saved.value = false
}
function teamChanged(g: { scorer: string }) {
  g.scorer = ''
  saved.value = false
}
async function save() {
  error.value = ''
  saving.value = true
  try {
    const info = await api.known(props.match, {
      score: score.value,
      start: play.value.start || null,
      end: play.value.end || null,
      goals: goals.value
        .filter((g) => g.t || g.team)
        .map((g) => ({ t: g.t || null, team: g.team || null, scorer: g.scorer || null })),
    })
    saved.value = true
    emit('saved', info)
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack">
        <h2>
          {{ t('football.known.title') }} <small class="muted">{{ t('football.optional') }}</small>
        </h2>
        <small>{{ t('football.known.help') }}</small>
      </div>
      <button class="btn ghost sm" @click="open = !open">
        {{ open ? t('football.fold') : t('football.known.fill') }}
      </button>
    </header>
    <template v-if="open">
      <div class="row score">
        <label v-for="x in teams" :key="x.id" class="field">
          {{ t('football.known.goalsOf', { team: x.name }) }}
          <input
            v-model="score[x.id]"
            type="number"
            min="0"
            inputmode="numeric"
            placeholder="?"
            @input="saved = false"
          />
        </label>
      </div>
      <div class="stack">
        <b>{{ t('football.known.play') }}</b>
        <small class="muted">{{ t('football.known.playHelp') }}</small>
        <div class="row play">
          <label class="field">
            {{ t('football.known.startsAt') }}
            <input
              v-model="play.start"
              type="text"
              class="time"
              placeholder="0:00"
              inputmode="numeric"
              @input="saved = false"
            />
          </label>
          <label class="field">
            {{ t('football.known.endsAt') }}
            <input
              v-model="play.end"
              type="text"
              class="time"
              :placeholder="t('football.known.end')"
              inputmode="numeric"
              @input="saved = false"
            />
          </label>
        </div>
      </div>
      <div class="stack">
        <b>{{ t('football.known.goals') }}</b>
        <small class="muted">{{ t('football.known.goalsHelp') }}</small>
        <div v-for="(g, k) in goals" :key="k" class="row goal">
          <input
            v-model="g.t"
            type="text"
            class="time"
            placeholder="mm:ss"
            inputmode="numeric"
            :aria-label="t('football.known.goalTime')"
            @input="saved = false"
          />
          <select v-model="g.team" :aria-label="t('football.team')" @change="teamChanged(g)">
            <option value="">{{ t('football.known.whichTeam') }}</option>
            <option v-for="x in teams" :key="x.id" :value="x.id">{{ x.name }}</option>
          </select>
          <select
            v-model="g.scorer"
            :aria-label="t('football.known.scorer')"
            :disabled="!rosterOf(g.team).length"
            @change="saved = false"
          >
            <option value="">{{ t('football.known.whichScorer') }}</option>
            <option v-for="n in rosterOf(g.team)" :key="n" :value="n">{{ n }}</option>
          </select>
          <button class="btn ghost sm" :aria-label="t('football.known.removeGoal')" @click="remove(k)">✕</button>
        </div>
        <div class="row">
          <button class="btn sm" @click="add">+ {{ t('football.known.addGoal') }}</button>
        </div>
      </div>
      <p v-if="error" class="error-box">{{ error }}</p>
      <div class="row">
        <button class="btn primary" :disabled="saving || busy" @click="save">
          {{ saving ? t('football.saving') : t('football.save') }}
        </button>
        <small v-if="saved" class="muted">{{ t('football.known.saved') }}</small>
      </div>
    </template>
  </section>
</template>

<style scoped>
.score input {
  max-width: 120px;
}
.goal {
  flex-wrap: wrap;
  align-items: center;
}
.goal .time,
.play .time {
  width: 90px;
  flex: none;
}
.play .field {
  flex: none;
}
.goal select {
  width: auto;
  flex: 1 1 140px;
}
</style>
