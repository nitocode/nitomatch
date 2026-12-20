<script setup lang="ts">
// The line-up, an optional step: on a picture of the match, everybody seen is framed, the players as the
// analysis found them already named (A1, B3...). The owner confirms who plays, each one's team and identity,
// with a name or a shirt number if they wish; whoever is not picked on that picture is not a player (a referee,
// a coach, the public), for as long as they are followed. The results are then computed again from what was
// detected (no video read again). Without a line-up, the analysis finds the players on its own.
import { computed, inject, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, ralliesOf, type LineupState, type MatchInfo, type Team } from '../lib/api'
import { clock, teamColour, teamName } from '../lib/format'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t } = useI18n()
const reload = inject<() => Promise<void>>('reload', async () => {})
const store = useResults()
const TEAMS: Team[] = ['A', 'B']
const MOST = 8 // identities of a team: six on the court, the libero, one to spare

const analysed = computed(() => props.info.status === 'analysed')
const rallies = computed(() => ralliesOf(store.doc.value).filter((r) => !r.ignored))
const length = computed(() => props.info.duration_s || rallies.value.at(-1)?.end_t || 0)
const at = ref<number | null>(null)
/** the picture shown: chosen, else the one saved, else a moment after the first serve (everybody on court) */
const moment = computed(
  () => at.value ?? seenSaved.value ?? (rallies.value[0] ? rallies.value[0].t + 1.0 : length.value / 3),
)
const seenSaved = ref<number | null>(null)

const seen = ref<LineupState | null>(null)
/** per person of the picture: the identity given (A3), null: not a player */
const picks = ref<(string | null)[]>([])
const selected = ref<number | null>(null)
const dirty = ref(false)
const loading = ref(false)
const saving = ref(false)
const error = ref('')
const note = ref('')
const size = computed<[number, number]>(() => props.info.size || [1920, 1080])

/** what the analysis made of each person; an identity it gave twice on the picture (one person seen as two
 * boxes) is kept on the bigger box only */
function proposed(found: LineupState): (string | null)[] {
  const area = (b: number[]) => (b[2] - b[0]) * (b[3] - b[1])
  const best = new Map<string, number>()
  found.people.forEach((p, k) => {
    if (p.id && (!best.has(p.id) || area(p.box) > area(found.people[best.get(p.id)!].box))) best.set(p.id, k)
  })
  return found.people.map((p, k) => (p.id && best.get(p.id) === k ? p.id : null))
}

let pending: AbortController | null = null
let timer: number | undefined
async function load() {
  if (!analysed.value) return
  pending?.abort()
  const mine = new AbortController()
  pending = mine
  loading.value = true
  try {
    const found = await api.lineup(props.match, moment.value)
    if (mine.signal.aborted) return
    seen.value = found
    if (at.value === null && seenSaved.value === null && found.saved.length) {
      // a line-up was saved: show its picture
      seenSaved.value = found.saved[0].t
      return
    }
    picks.value = proposed(found)
    selected.value = null
    dirty.value = false
    error.value = ''
  } catch (e) {
    if ((e as Error).name !== 'AbortError') error.value = (e as Error).message
  } finally {
    if (pending === mine) loading.value = false
  }
}
watch(
  () => [moment.value, analysed.value],
  () => {
    clearTimeout(timer)
    timer = window.setTimeout(load, 200)
  },
  { immediate: true },
)
// the results computed again after a save: the picture shows who the analysis now made of each person
watch(
  () => props.info.job?.state,
  (now, before) => {
    if (before && before !== now && now === 'done' && !dirty.value) load()
  },
)
onUnmounted(() => {
  clearTimeout(timer)
  pending?.abort()
})

const teamOf = (id: string | null): Team | null => (id ? (id[0] as Team) : null)
const counts = computed(() =>
  Object.fromEntries(TEAMS.map((team) => [team, picks.value.filter((p) => teamOf(p) === team).length])),
)
function free(team: Team, keep?: string | null): string | null {
  const used = new Set(picks.value.filter((p) => p && p !== keep))
  for (let k = 1; k <= MOST; k++) if (!used.has(`${team}${k}`)) return `${team}${k}`
  return null
}
function change(index: number, id: string | null) {
  // an identity is one person: whoever had it takes the one this person had
  const before = picks.value[index]
  const other = id ? picks.value.findIndex((p, k) => p === id && k !== index) : -1
  const next = [...picks.value]
  next[index] = id
  if (other >= 0) next[other] = before && teamOf(before) === teamOf(id) ? before : free(teamOf(id) as Team, id)
  picks.value = next
  dirty.value = true
  note.value = ''
}
function click(index: number) {
  if (picks.value[index]) {
    selected.value = index
    return
  }
  const team: Team = counts.value.A <= counts.value.B ? 'A' : 'B'
  const id = free(team) ?? free(team === 'A' ? 'B' : 'A')
  if (!id) return
  change(index, id)
  selected.value = index
}
function setTeam(team: Team) {
  if (selected.value === null) return
  const current = picks.value[selected.value]
  if (teamOf(current) === team) return
  const id = free(team)
  if (id) change(selected.value, id)
}
function remove() {
  if (selected.value === null) return
  change(selected.value, null)
  selected.value = null
}
function cancel() {
  picks.value = seen.value ? proposed(seen.value) : []
  selected.value = null
  dirty.value = false
}
const chosen = computed(() => (selected.value === null ? null : picks.value[selected.value]))
const options = computed(() =>
  chosen.value ? Array.from({ length: MOST }, (_, k) => `${chosen.value![0]}${k + 1}`) : [],
)

/** the next or the previous rally, a moment after its serve */
function hop(step: 1 | -1) {
  const now = moment.value
  const list = rallies.value
  const next =
    step > 0 ? list.find((r) => r.t + 1.0 > now + 0.5) : [...list].reverse().find((r) => r.t + 1.0 < now - 0.5)
  if (next) at.value = next.t + 1.0
}

async function save() {
  if (!seen.value) return
  saving.value = true
  error.value = ''
  try {
    const people = seen.value.people
    await api.saveLineup(props.match, {
      view: seen.value.view,
      frame: seen.value.frame,
      players: people.flatMap((p, k) => (picks.value[k] ? [{ box: p.box, id: picks.value[k] as string }] : [])),
      others: people.flatMap((p, k) => (picks.value[k] ? [] : [{ box: p.box }])),
    })
    dirty.value = false
    note.value = t('volleyball.lineup.saved')
    seenSaved.value = seen.value.t
    await reload()
    await load()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
async function clear() {
  if (!confirm(t('volleyball.lineup.confirmClear'))) return
  saving.value = true
  try {
    await api.clearLineup(props.match)
    note.value = t('volleyball.lineup.cleared')
    seenSaved.value = null
    await reload()
    await load()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}

// ---- names and shirt numbers: what was said of the match (info.players), saved as they are typed
const said = computed(() => props.info.players || {})
let typing: number | undefined
function rename(id: string, field: 'name' | 'number', value: string) {
  const all = { ...said.value }
  const before = all[id] || { name: null, number: null }
  const number = field === 'number' ? (value.trim() === '' ? null : Number(value)) : before.number
  all[id] = {
    name: field === 'name' ? value.trim() || null : before.name,
    number: number !== null && Number.isInteger(number) && number >= 0 && number < 100 ? number : null,
  }
  clearTimeout(typing)
  typing = window.setTimeout(async () => {
    try {
      await api.update(props.match, { players: all })
      await reload()
    } catch (e) {
      error.value = (e as Error).message
    }
  }, 600)
}
const listed = computed(() =>
  TEAMS.map((team) => ({
    team,
    ids: picks.value
      .map((p, k) => ({ id: p, k }))
      .filter((x) => teamOf(x.id) === team)
      .sort((a, b) => Number(a.id!.slice(1)) - Number(b.id!.slice(1))),
  })),
)
/** the number read on the shirt, when the owner gave none */
const read = (id: string) => store.doc.value?.players.find((p) => p.id === id)?.number ?? null
const labelOf = (id: string) => {
  const s = said.value[id]
  const number = s?.number ?? read(id)
  return [id, number != null ? `#${number}` : '', s?.name || ''].filter(Boolean).join(' ')
}
</script>

<template>
  <div class="stack big">
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!analysed" class="notice warn">
      {{ t('volleyball.lineup.needAnalysis') }}
    </p>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>
            {{ t('volleyball.lineup.title') }} <span class="optional">{{ t('volleyball.lineup.optional') }}</span>
          </h2>
          <small>{{ t('volleyball.lineup.help') }}</small>
        </div>
      </header>

      <div v-if="analysed" class="layout">
        <div class="stack tight">
          <div class="frame" :class="{ busy: loading }">
            <img v-if="seen" :src="api.frameUrl(match, seen.t)" :alt="t('volleyball.lineup.picture')" />
            <svg v-if="seen" class="boxes" :viewBox="`0 0 ${size[0]} ${size[1]}`" preserveAspectRatio="xMidYMid meet">
              <g
                v-for="(p, k) in seen.people"
                :key="k"
                class="person"
                :class="{ picked: !!picks[k], selected: selected === k }"
                role="button"
                :aria-label="picks[k] ? labelOf(picks[k]!) : t('volleyball.lineup.notPlayer')"
                @click="click(k)"
              >
                <rect
                  :x="p.box[0]"
                  :y="p.box[1]"
                  :width="p.box[2] - p.box[0]"
                  :height="p.box[3] - p.box[1]"
                  :stroke="picks[k] ? teamColour(info.teams, teamOf(picks[k])) : '#ffffff'"
                />
                <g v-if="picks[k]">
                  <rect
                    class="tag"
                    :x="p.box[0]"
                    :y="p.box[1] - size[1] * 0.03"
                    :width="Math.max(size[1] * 0.045, labelOf(picks[k]!).length * size[1] * 0.0125)"
                    :height="size[1] * 0.028"
                    :fill="teamColour(info.teams, teamOf(picks[k]))"
                  />
                  <text :x="p.box[0] + size[1] * 0.005" :y="p.box[1] - size[1] * 0.009" :font-size="size[1] * 0.021">
                    {{ labelOf(picks[k]!) }}
                  </text>
                </g>
              </g>
            </svg>
            <p v-if="!seen" class="muted">{{ t('volleyball.lineup.loading') }}</p>
          </div>
          <div class="field-row">
            <button
              class="btn sm"
              type="button"
              :disabled="dirty"
              :title="t('volleyball.lineup.prev')"
              @click="hop(-1)"
            >
              ⏮
            </button>
            <input
              class="grow"
              type="range"
              min="0"
              :max="length"
              step="0.1"
              :value="moment"
              :disabled="dirty"
              :aria-label="t('volleyball.lineup.moment')"
              @input="at = Number(($event.target as HTMLInputElement).value)"
            />
            <button class="btn sm" type="button" :disabled="dirty" :title="t('volleyball.lineup.next')" @click="hop(1)">
              ⏭
            </button>
            <small class="value">{{ clock(seen ? seen.t : moment) }}</small>
          </div>
          <small>{{ dirty ? t('volleyball.lineup.dirty') : t('volleyball.lineup.pickHelp') }}</small>
        </div>

        <div class="stack side">
          <div v-if="chosen" class="selected stack tight">
            <b>{{ labelOf(chosen) }}</b>
            <div class="seg">
              <button
                v-for="team in TEAMS"
                :key="team"
                type="button"
                :class="{ on: teamOf(chosen) === team }"
                @click="setTeam(team)"
              >
                {{ teamName(info.teams, team) }}
              </button>
            </div>
            <label class="field-row">
              <span>{{ t('volleyball.lineup.identity') }}</span>
              <select :value="chosen" @change="change(selected!, ($event.target as HTMLSelectElement).value)">
                <option v-for="o in options" :key="o" :value="o">{{ labelOf(o) }}</option>
              </select>
            </label>
            <button class="btn sm ghost danger" type="button" @click="remove">
              {{ t('volleyball.lineup.notPlayer') }}
            </button>
          </div>
          <p v-else class="muted">{{ t('volleyball.lineup.select') }}</p>

          <div v-for="group in listed" :key="group.team" class="team stack tight">
            <div class="spread">
              <b :style="{ color: teamColour(info.teams, group.team) }">{{ teamName(info.teams, group.team) }}</b>
              <small :class="{ warn: group.ids.length > 6 }">
                {{ t('volleyball.lineup.count', { n: group.ids.length }) }}
              </small>
            </div>
            <ul>
              <li v-for="x in group.ids" :key="x.id!" :class="{ on: selected === x.k }" @click="selected = x.k">
                <span class="id">{{ x.id }}</span>
                <input
                  class="number"
                  type="number"
                  min="0"
                  max="99"
                  :placeholder="read(x.id!) != null ? `#${read(x.id!)}` : t('volleyball.lineup.number')"
                  :value="said[x.id!]?.number ?? ''"
                  @input="rename(x.id!, 'number', ($event.target as HTMLInputElement).value)"
                />
                <input
                  type="text"
                  :placeholder="t('volleyball.lineup.name')"
                  :value="said[x.id!]?.name ?? ''"
                  @input="rename(x.id!, 'name', ($event.target as HTMLInputElement).value)"
                />
              </li>
            </ul>
          </div>
        </div>
      </div>

      <div v-if="analysed" class="row">
        <button class="btn primary" type="button" :disabled="!seen || saving || !dirty" @click="save">
          {{ t('volleyball.lineup.save') }}
        </button>
        <button v-if="dirty" class="btn" type="button" @click="cancel">{{ t('volleyball.lineup.cancel') }}</button>
        <button
          v-if="seen && seen.saved.length && !dirty"
          class="btn ghost"
          type="button"
          :disabled="saving"
          @click="clear"
        >
          {{ t('volleyball.lineup.clear') }}
        </button>
        <small v-if="note">{{ note }}</small>
        <small v-else-if="seen && seen.saved.length">
          {{ t('volleyball.lineup.savedAt', { t: clock(seen.saved[0].t) }) }}
        </small>
        <small v-else>{{ t('volleyball.lineup.auto') }}</small>
      </div>
    </section>
  </div>
</template>

<style scoped>
.optional {
  font-size: 12px;
  font-weight: 600;
  color: var(--muted);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 1px 8px;
  margin-left: 6px;
  vertical-align: middle;
}
.layout {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1fr) minmax(240px, 300px);
  align-items: start;
}
@media (max-width: 900px) {
  .layout {
    grid-template-columns: 1fr;
  }
}
.frame {
  position: relative;
  aspect-ratio: 16 / 9;
  background: #000;
  border-radius: var(--radius);
  overflow: hidden;
  display: grid;
  place-items: center;
}
.frame img,
.frame .boxes {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.frame.busy img {
  opacity: 0.85;
}
.person {
  cursor: pointer;
}
.person rect:first-child {
  fill: rgba(255, 255, 255, 0.04);
  stroke-width: 2;
  stroke-dasharray: 6 4;
  vector-effect: non-scaling-stroke;
  filter: drop-shadow(0 0 1.5px rgba(0, 0, 0, 0.9));
}
.person.picked rect:first-child {
  stroke-dasharray: none;
  stroke-width: 3;
}
.person.selected rect:first-child {
  stroke-width: 5;
  fill: rgba(255, 255, 255, 0.12);
}
.person:hover rect:first-child {
  fill: rgba(255, 255, 255, 0.1);
}
.person text {
  fill: #04121c;
  font-weight: 700;
  pointer-events: none;
}
.person .tag {
  stroke: none;
}
.field-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.grow {
  flex: 1;
}
.value {
  min-width: 48px;
  font-variant-numeric: tabular-nums;
}
.selected {
  padding: 10px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
.team ul {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 4px;
}
.team li {
  display: grid;
  grid-template-columns: 34px 64px minmax(0, 1fr);
  gap: 6px;
  align-items: center;
  padding: 2px 4px;
  border-radius: 6px;
  cursor: pointer;
}
.team li.on {
  background: color-mix(in srgb, var(--accent, #4fd8ff) 16%, transparent);
}
.team .id {
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.team input {
  min-width: 0;
}
.warn {
  color: var(--warn, #f2b705);
}
</style>
