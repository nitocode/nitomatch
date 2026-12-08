<script setup lang="ts">
// The composition of the match, editable at any time: the game (how many players a team has on the pitch, 5 to 11,
// and whether there is a referee), then for each team its name, shirt colour, goalkeeper habit, how many different
// players it had (substitutes included) and their first names. Written in the match file; the identities follow it
// (a team never gets more players than said here).
import { computed, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type GoalkeeperHabit, type MatchInfo } from '../lib/api'
import { COLOURS, GOALKEEPERS, colourKey, isKnownColour, swatch } from '../lib/colours'

interface TeamForm {
  id: string
  name: string
  colour: string
  goalkeeper: GoalkeeperHabit
  goalkeeper_colour: string
  size: number | ''
}
interface GameForm {
  /** players of a team on the pitch; '': not said (five-a-side) */
  players_per_side: number | ''
  /** null: not said in the match file, and not touched here (it is then left as it is) */
  referee: boolean | null
  referee_colour: string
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
const fromInfo = (info: MatchInfo): { game: GameForm; teams: TeamForm[]; players: PlayerForm[] } => ({
  game: {
    players_per_side: info.game.players_per_side ?? '',
    referee: info.game.referee,
    referee_colour: info.game.referee_colour || '',
  },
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
// the game: players of a team on the pitch when said (0: not said), a referee or not (not said: one when the match
// file gives a referee's colour)
const perSide = computed(() => Number(form.game.players_per_side) || 0)
const referee = computed({
  get: () => form.game.referee ?? props.info.game.has_referee,
  set: (value: boolean) => {
    form.game.referee = value
    touch()
  },
})
// how many players the analysis will look for: the number given, at least the names listed; else the names listed,
// and at least a full side once the game is said; five when nothing is said
const squad = (x: TeamForm, size: number | '' = x.size) => {
  const names = listed(x.id).length
  if (Number(size)) return Math.max(Number(size), names)
  return perSide.value ? Math.max(names, perSide.value) : names || props.info.game.players
}
const count = (x: TeamForm) => squad(x)
const names = computed(() => form.players.map((p) => p.name.trim()).filter(Boolean))
const twice = computed(() => names.value.filter((n, k) => names.value.indexOf(n) !== k))
function touch() {
  saved.value = false
}
function add(team: string) {
  for (const name of typing[team]
    .split(/[,\n]/)
    .map((n) => n.trim())
    .filter(Boolean)) {
    if (!names.value.includes(name))
      form.players.push({ key: uid++, name, was: '', team, number: '', goalkeeper: false, note: '' })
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
      game: {
        players_per_side: form.game.players_per_side === '' ? null : Number(form.game.players_per_side),
        referee: form.game.referee,
        referee_colour: form.game.referee_colour,
      },
      teams: form.teams.map((x) => ({ ...x, size: x.size === '' ? null : Number(x.size) })),
      players: form.players
        .filter((p) => p.name.trim())
        .map((p) => ({
          name: p.name.trim(),
          was: p.was,
          team: p.team,
          number: p.number === '' ? null : Number(p.number),
          goalkeeper: p.goalkeeper,
          note: p.note,
        })),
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
      <span class="badge">
        {{ t('football.game.aSide', { n: perSide || info.game.players }) }} ·
        {{ referee ? t('football.game.withReferee') : t('football.game.noReferee') }}
      </span>
      <span v-for="x in form.teams" :key="x.id" class="badge">
        <span class="dot" :style="{ background: swatch(x.colour) || 'var(--dim)' }"></span>
        {{ x.name }}: {{ t('football.nPlayers', count(x)) }}
        <template v-if="listed(x.id).length < count(x)">
          ({{ t('football.composition.named', listed(x.id).length) }})</template
        >
      </span>
    </div>
    <fieldset v-if="open" class="team game">
      <legend>{{ t('football.game.title') }}</legend>
      <div class="row">
        <label class="field per-side">
          {{ t('football.game.players') }}
          <input
            v-model="form.game.players_per_side"
            type="number"
            :min="info.game.min"
            :max="info.game.max"
            inputmode="numeric"
            :placeholder="String(info.game.players)"
            @input="touch"
          />
        </label>
        <label class="field grow">
          {{ t('football.game.referee') }}
          <select v-model="referee">
            <option :value="false">{{ t('football.game.refereeNo') }}</option>
            <option :value="true">{{ t('football.game.refereeYes') }}</option>
          </select>
        </label>
        <label v-if="referee" class="field grow">
          {{ t('football.game.refereeColour') }}
          <select v-model="form.game.referee_colour" @change="touch">
            <option value="">{{ t('football.game.refereeColourUnknown') }}</option>
            <option
              v-if="form.game.referee_colour && !isKnownColour(form.game.referee_colour)"
              :value="form.game.referee_colour"
            >
              {{ form.game.referee_colour }}
            </option>
            <option v-for="[v] in COLOURS" :key="v" :value="v">{{ t(`football.colour.${colourKey(v)}`) }}</option>
          </select>
        </label>
      </div>
      <small class="muted">{{ t('football.game.playersHelp', { min: info.game.min, max: info.game.max }) }}</small>
      <small v-if="referee" class="muted">{{
        form.game.referee_colour ? t('football.game.refereeHelp') : t('football.game.refereeNoColourHelp')
      }}</small>
    </fieldset>
    <div v-if="open" class="cards">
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
            <template v-if="x.colour === ''">{{ t('football.composition.mixedHelp') }} </template>{{
              t('football.composition.colourHelp')
            }}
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
            <input
              v-model="x.size"
              type="number"
              min="1"
              max="30"
              inputmode="numeric"
              :placeholder="String(squad(x, ''))"
              @input="touch"
            />
          </label>
        </div>
        <small class="muted">{{ t('football.composition.sizeHelp') }}</small>
        <div class="stack tight">
          <small class="label">{{
            t('football.composition.playersOf', { n: listed(x.id).length, total: count(x) })
          }}</small>
          <div v-for="p in listed(x.id)" :key="p.key" class="row player">
            <input
              v-model="p.name"
              type="text"
              class="name"
              :aria-label="t('football.composition.firstName')"
              @input="touch"
            />
            <input
              v-model="p.number"
              class="number"
              type="number"
              min="0"
              :placeholder="t('football.composition.numberShort')"
              inputmode="numeric"
              :aria-label="t('football.composition.number')"
              @input="touch"
            />
            <label v-if="x.goalkeeper === 'fixed'" class="keeper">
              <input v-model="p.goalkeeper" type="checkbox" @change="touch" /> {{ t('football.composition.keeper') }}
            </label>
            <button
              class="btn ghost sm"
              :title="t('football.composition.swap')"
              :aria-label="t('football.composition.swap')"
              @click="move(p)"
            >
              ⇄
            </button>
            <button
              class="btn ghost sm"
              :aria-label="t('football.composition.remove', { name: p.name })"
              @click="remove(p)"
            >
              ✕
            </button>
          </div>
          <div class="row">
            <input
              v-model="typing[x.id]"
              type="text"
              class="grow"
              :placeholder="t('football.composition.addHelp')"
              @keyup.enter="add(x.id)"
            />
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
.per-side {
  flex: 0 1 240px;
}
.game {
  margin-bottom: 12px;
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
