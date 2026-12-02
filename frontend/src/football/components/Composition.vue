<script setup lang="ts">
// The composition of the match, editable at any time: for each team its name, shirt colour, goalkeeper habit, how
// many different players it had (substitutes included) and their first names. Written in the match file; the
// identities follow it (a team never gets more players than said here).
import { computed, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type GoalkeeperHabit, type MatchInfo } from '../lib/api'
import { COLOURS, GOALKEEPERS, colourKey, swatch } from '../lib/colours'

interface TeamForm {
  id: string
  name: string
  colour: string
  goalkeeper: GoalkeeperHabit
  goalkeeper_colour: string
  size: number | ''
}
interface PlayerForm {
  /** a stable key per row (the name changes while it is typed) */
  key: number
  name: string
  /** the name before this edit: what names.yaml said of them follows the new one */
  was: string
  team: string
  number: number | ''
  goalkeeper: boolean
  note: string
}

const props = defineProps<{ match: string; info: MatchInfo; busy?: boolean }>()
const emit = defineEmits<{ saved: [info: MatchInfo] }>()
const { t } = useI18n()

let uid = 0
const fromInfo = (info: MatchInfo): { teams: TeamForm[]; players: PlayerForm[] } => ({
  teams: info.teams.map((x) => ({
    id: x.id,
    name: x.name,
    colour: x.colour || '',
    goalkeeper: x.goalkeeper || 'rotating',
    goalkeeper_colour: x.goalkeeper_colour || '',
    size: x.size || '',
  })),
  players: info.roster.map((p) => ({
    key: uid++,
    name: p.name,
    was: p.name,
    team: p.team,
    number: p.number ?? '',
    goalkeeper: !!p.goalkeeper,
    note: p.note || '',
  })),
})
const form = reactive(fromInfo(props.info))
const typing = reactive<Record<string, string>>(Object.fromEntries(props.info.teams.map((x) => [x.id, ''])))
const open = ref(!props.info.roster.length)
const error = ref('')
const saving = ref(false)
const saved = ref(false)

const listed = (team: string) => form.players.filter((p) => p.team === team)
// how many players the analysis will look for: the number given, at least the names listed; 5 by default
const count = (x: TeamForm) => Math.max(Number(x.size) || 0, listed(x.id).length) || 5
const names = computed(() => form.players.map((p) => p.name.trim()).filter(Boolean))
const twice = computed(() => names.value.filter((n, k) => names.value.indexOf(n) !== k))
function touch() {
  saved.value = false
}
function add(team: string) {
  for (const name of typing[team].split(/[,\n]/).map((n) => n.trim()).filter(Boolean)) {
    if (!names.value.includes(name)) form.players.push({ key: uid++, name, was: '', team, number: '', goalkeeper: false, note: '' })
  }
  typing[team] = ''
  touch()
}
function remove(player: PlayerForm) {
  form.players.splice(form.players.indexOf(player), 1)
  touch()
}
function move(player: PlayerForm) {
  player.team = form.teams.find((x) => x.id !== player.team)?.id ?? player.team
  touch()
}
function paint(x: TeamForm, colour: string) {
  x.colour = colour
  touch()
}

async function save() {
  error.value = ''
  saving.value = true
  try {
    const info = await api.composition(props.match, {
      teams: form.teams.map((x) => ({ ...x, size: x.size === '' ? null : Number(x.size) })),
      players: form.players
        .filter((p) => p.name.trim())
        .map((p) => ({ name: p.name.trim(), was: p.was, team: p.team, number: p.number === '' ? null : Number(p.number), goalkeeper: p.goalkeeper, note: p.note })),
    })
    Object.assign(form, fromInfo(info))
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
        <h2>{{ t('football.composition.title') }}</h2>
        <small>{{ t('football.composition.help') }}</small>
      </div>
      <button class="btn ghost sm" @click="open = !open">{{ open ? t('football.fold') : t('football.edit') }}</button>
    </header>
    <div v-if="!open" class="row summary">
      <span v-for="x in form.teams" :key="x.id" class="badge">
        <span class="dot" :style="{ background: swatch(x.colour) || 'var(--dim)' }"></span>
        {{ x.name }}: {{ t('football.nPlayers', count(x)) }}
        <template v-if="listed(x.id).length < count(x)"> ({{ t('football.composition.named', listed(x.id).length) }})</template>
      </span>
    </div>
    <div v-else class="cards">
      <fieldset v-for="x in form.teams" :key="x.id" class="team">
        <legend>
          <span class="dot" :style="{ background: swatch(x.colour) || 'var(--dim)' }"></span>
          {{ t('football.composition.team', { id: x.id }) }}
        </legend>
        <label class="field">{{ t('football.name') }}<input v-model="x.name" type="text" @input="touch" /></label>
        <div class="stack tight">
          <small class="label">{{ t('football.composition.colour') }}</small>
          <div class="swatches">
            <button
              v-for="[v, hex] in COLOURS"
              :key="v"
              type="button"
              class="swatch"
              :class="{ on: x.colour === v }"
              :style="{ background: hex }"
              :title="t(`football.colour.${colourKey(v)}`)"
              :aria-label="t(`football.colour.${colourKey(v)}`)"
              @click="paint(x, v)"
            ></button>
            <button type="button" class="btn sm" :class="{ primary: x.colour === '' }" @click="paint(x, '')">
              {{ t('football.composition.mixed') }}
            </button>
          </div>
          <small class="muted">
            <template v-if="x.colour === ''">{{ t('football.composition.mixedHelp') }} </template>{{ t('football.composition.colourHelp') }}
          </small>
        </div>
        <div class="row">
          <label class="field grow">
            {{ t('football.composition.goalkeeper') }}
            <select v-model="x.goalkeeper" @change="touch">
              <option v-for="g in GOALKEEPERS" :key="g" :value="g">{{ t(`football.goalkeeper.${g}`) }}</option>
            </select>
          </label>
          <label class="field size">
            {{ t('football.composition.size') }}
            <input v-model="x.size" type="number" min="1" max="30" inputmode="numeric" :placeholder="String(Math.max(listed(x.id).length, 5))" @input="touch" />
          </label>
        </div>
        <small class="muted">{{ t('football.composition.sizeHelp') }}</small>
        <div class="stack tight">
          <small class="label">{{ t('football.composition.playersOf', { n: listed(x.id).length, total: count(x) }) }}</small>
          <div v-for="p in listed(x.id)" :key="p.key" class="row player">
            <input v-model="p.name" type="text" class="name" :aria-label="t('football.composition.firstName')" @input="touch" />
            <input v-model="p.number" class="number" type="number" min="0" :placeholder="t('football.composition.numberShort')" inputmode="numeric" :aria-label="t('football.composition.number')" @input="touch" />
            <label v-if="x.goalkeeper === 'fixed'" class="keeper">
              <input v-model="p.goalkeeper" type="checkbox" @change="touch" /> {{ t('football.composition.keeper') }}
            </label>
            <button class="btn ghost sm" :title="t('football.composition.swap')" :aria-label="t('football.composition.swap')" @click="move(p)">⇄</button>
            <button class="btn ghost sm" :aria-label="t('football.composition.remove', { name: p.name })" @click="remove(p)">✕</button>
          </div>
          <div class="row">
            <input v-model="typing[x.id]" type="text" class="grow" :placeholder="t('football.composition.addHelp')" @keyup.enter="add(x.id)" />
            <button class="btn sm" :disabled="!typing[x.id].trim()" @click="add(x.id)">{{ t('football.add') }}</button>
          </div>
        </div>
      </fieldset>
    </div>
    <template v-if="open">
      <p v-if="twice.length" class="error-box">{{ t('football.composition.twice', { names: twice.join(', ') }) }}</p>
      <p v-if="error" class="error-box">{{ error }}</p>
      <div class="row">
        <button class="btn primary" :disabled="saving || busy || twice.length > 0" @click="save">
          {{ saving ? t('football.saving') : t('football.save') }}
        </button>
        <small v-if="saved" class="muted">{{ t('football.composition.saved') }}</small>
      </div>
    </template>
  </section>
</template>

<style scoped>
.tight {
  gap: 4px;
}
.label {
  font-weight: 600;
}
.team {
  gap: 12px;
}
.team legend {
  display: flex;
  align-items: center;
  gap: 6px;
}
.swatches {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.swatch {
  width: 28px;
  height: 28px;
  padding: 0;
  border-radius: 50%;
  border: 2px solid var(--line);
  cursor: pointer;
}
.swatch.on {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.grow {
  flex: 1 1 160px;
}
.size {
  flex: 0 1 150px;
}
.player {
  flex-wrap: nowrap;
  gap: 6px;
}
.player .name {
  flex: 1;
  min-width: 0;
}
.player .number {
  width: 70px;
  flex: none;
}
.keeper {
  display: flex;
  gap: 4px;
  align-items: center;
  font-size: 13px;
  white-space: nowrap;
}
.keeper input {
  accent-color: var(--accent);
}
.summary .badge {
  text-transform: none;
  letter-spacing: 0;
  font-size: 13px;
}
</style>
