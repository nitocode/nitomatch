<script setup lang="ts">
// Naming the players, team by team: their pictures, a few numbers to recognise them (who ran most, who scored),
// the first names of the match file one tap away, and how many are left. Saving recalculates the identities. The
// same name on two players found says they are one (a double): they are joined. A player found can also be several
// people (pictures of different players): each picture is named on its own, the pieces are then kept apart. Naming
// on the video is the other way. A recalculation started earlier (the page left meanwhile) is followed again when the
// page opens; one refused because another runs follows that one. Its progress stays in the bar at the bottom.
// The players found are numbered again by each recalculation (A1, A2... in their order): a first name saved is
// then the analysis's, and one typed meanwhile follows the player's pictures, not the number. What the
// recalculation left without a name is said, with why.
import { computed, onMounted, onUnmounted, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import ColourGroups from '../components/ColourGroups.vue'
import SlowLoading from '../components/SlowLoading.vue'
import { api, followJob, isRunning, type Job, type MatchInfo } from '../lib/api'
import { clock, num } from '../lib/format'
import { placeNames } from '../lib/naming'
import { jobShare } from '../lib/progress'
import { theme } from '../lib/theme'

/** a picture of a player found: a moment of a piece of track of a camera */
interface View {
  picture: string
  camera: string
  track: number
  piece: number
  time: number
  /** what the owner said of this piece: a first name, "@<team>" or "@none" */
  said: string | null
}
interface Found {
  id: string
  name: string | null
  team: string | null
  role: string | null
  cameras: string[]
  views: View[]
}

const props = defineProps<{ match: string }>()
const { t } = useI18n()
const info = ref<MatchInfo | null>(null)
const players = ref<Found[] | null>(null)
/** player id -> match.json stats, when the results exist */
const stats = ref<Record<string, Record<string, number | null>>>({})
const names = reactive<Record<string, string>>({})
const job = ref<Job | null>(null)
const error = ref('')
const only = ref<'all' | 'todo'>('all')
/** the picture tapped */
const picking = ref<{ player: string; view: View } | null>(null)
/** a first name not in the composition */
const other = ref('')
/** things said of the pictures on this page (named, erased) */
const tagged = ref(0)
/** things said that the results do not have yet */
const pending = ref(false)
const busy = ref(false)
/** the recalculation followed was already running when names were saved: it ends before they can be */
const joined = ref(false)
/** the names as the analysis last gave them (or as saved since): a name typed since stays when the page loads
 * again, on the player of the same pictures */
const given: Record<string, string> = {}
/** what the last recalculation left: players without a first name, names typed meanwhile not placed again */
const outcome = ref<{ left: number; lost: string[] } | null>(null)
let stop: (() => void) | null = null

async function load() {
  const [m, list, results] = await Promise.allSettled([
    api.match(props.match),
    api.players(props.match),
    api.results(props.match),
  ])
  if (m.status === 'rejected') throw m.reason
  if (list.status === 'rejected') throw list.reason
  info.value = m.value
  const lost = place(players.value, list.value as Found[])
  players.value = list.value as Found[]
  stats.value =
    results.status === 'fulfilled' ? Object.fromEntries(results.value.match.players.map((p) => [p.id, p.stats])) : {}
  pending.value = results.status === 'fulfilled' && !!results.value.pending
  // a recalculation of this match started before the page opened (or elsewhere): followed here
  if (!isRunning(job.value) && isRunning(m.value.job)) follow(m.value.job!)
  return lost
}
/** the names of the players found now (lib/naming): returns the typed names that found no one */
function place(before: Found[] | null, after: Found[]): string[] {
  const placed = placeNames(before, after, names, given)
  for (const id of Object.keys(names)) delete names[id]
  for (const id of Object.keys(given)) delete given[id]
  Object.assign(names, placed.names)
  Object.assign(given, placed.given)
  return placed.lost
}
onMounted(() =>
  load().catch((e) => {
    error.value = (e as Error).message
  }),
)
onUnmounted(() => stop?.())

const teams = computed(() => info.value?.teams || [])
const colourOf = (id: string | null) =>
  theme.value.series[teams.value.findIndex((x) => x.id === id)] || theme.value.muted
const roster = computed(() => info.value?.roster || [])
const typed = (id: string) => (names[id] || '').trim()
const changed = computed(() => (players.value || []).filter((p) => (p.name || '') !== typed(p.id)))
const named = computed(() => (players.value || []).filter((p) => typed(p.id)).length)
const duplicates = computed(() => {
  const seen: Record<string, number> = {}
  for (const v of Object.values(names)) if (v.trim()) seen[v.trim()] = (seen[v.trim()] || 0) + 1
  return Object.keys(seen).filter((k) => seen[k] > 1)
})
const running = computed(() => isRunning(job.value))
const stepsDone = computed(() => (job.value ? job.value.steps.filter((s) => s.state === 'done').length : 0))
const share = computed(() => jobShare(job.value))
/** the step being computed, else the next one */
const current = computed(
  () => job.value?.steps.find((s) => s.state === 'running') || job.value?.steps.find((s) => s.state === 'waiting'),
)
// the groups shown: each team, then the players without a team
const groups = computed(() => {
  const all = players.value || []
  const list = all.filter((p) => only.value === 'all' || !typed(p.id))
  const out = teams.value.map((x) => ({
    id: x.id,
    name: x.name,
    colour: colourOf(x.id),
    players: list.filter((p) => p.team === x.id),
    total: all.filter((p) => p.team === x.id).length,
    named: all.filter((p) => p.team === x.id && typed(p.id)).length,
  }))
  const rest = list.filter((p) => !teams.value.some((x) => x.id === p.team))
  if (rest.length) {
    out.push({
      id: '',
      name: t('football.noTeam'),
      colour: theme.value.muted,
      players: rest,
      total: rest.length,
      named: rest.filter((p) => typed(p.id)).length,
    })
  }
  return out.filter((g) => g.players.length || only.value === 'all')
})
// the first names of the match file not given yet, the player's team first
function free(p: Found) {
  const used = new Set(
    Object.values(names)
      .map((v) => v.trim())
      .filter(Boolean),
  )
  const left = roster.value.filter((r) => !used.has(r.name))
  return [...left.filter((r) => r.team === p.team), ...left.filter((r) => r.team !== p.team)].slice(0, 6)
}

async function cancel() {
  if (!job.value) return
  try {
    job.value = await api.cancel(job.value.id)
  } catch (e) {
    error.value = (e as Error).message
  }
}
function follow(j: Job) {
  job.value = j
  picking.value = null
  stop?.()
  stop = followJob(j.id, async (state) => {
    job.value = state
    if (state.state === 'done') {
      tagged.value = 0
      const lost = await load()
      outcome.value = { left: (players.value || []).filter((p) => !p.name).length, lost }
    }
    if (!isRunning(state)) joined.value = false
  })
}
// the first names typed are saved (and recomputed); with none, what was said of the pictures is recomputed. Once
// sent they are the analysis's: the recalculation gives them back, maybe under other numbers.
async function save() {
  error.value = ''
  outcome.value = null
  const sent = Object.fromEntries(changed.value.map((p) => [p.id, typed(p.id)]))
  try {
    if (Object.keys(sent).length) {
      const started = await api.names(props.match, sent)
      Object.assign(given, sent)
      follow(started)
    } else follow(await api.recompute(props.match))
  } catch (e) {
    // one computation at a time: when this match's runs already, it is followed instead
    const running = await api.match(props.match).then(
      (m) => m.job,
      () => null,
    )
    if (isRunning(running)) {
      joined.value = true
      follow(running!)
    } else error.value = (e as Error).message
  }
}

// one picture, named on its own: "this piece of track is Leo" (or someone of a team, or not a player), in the
// camera's names.yaml like a tap on the video. The pictures of the same piece say the same.
const teamName = (id: string) => teams.value.find((x) => x.id === id)?.name || id
const whoLabel = (who: string) =>
  who === '@none' ? t('football.tag.notAPlayer') : who.startsWith('@') ? `${teamName(who.slice(1))} ?` : who
const isPicking = (p: Found, v: View) => picking.value?.player === p.id && picking.value.view === v
function pickView(p: Found, v: View) {
  picking.value = isPicking(p, v) ? null : { player: p.id, view: v }
  other.value = ''
}
// the first names of the match file by team, the team of the player found first
const byTeam = (p: Found) =>
  [...teams.value]
    .sort((a, b) => Number(b.id === p.team) - Number(a.id === p.team))
    .map((x) => ({ ...x, colour: colourOf(x.id), players: roster.value.filter((r) => r.team === x.id) }))
async function tagView(who: string) {
  const v = picking.value?.view
  if (!v || busy.value) return
  busy.value = true
  error.value = ''
  try {
    const res = await api.tag(props.match, v.camera, v.track, v.time, who)
    pending.value = res.pending
    for (const p of players.value || []) {
      for (const w of p.views || [])
        if (w.camera === v.camera && w.track === v.track && w.piece === v.piece) w.said = who || null
    }
    tagged.value++
    picking.value = null
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
// how many players each team should have (the composition), against how many were found
const expected = (team: string) => info.value?.teams.find((x) => x.id === team)?.players
const facts = (p: Found) => {
  const s = stats.value[p.id]
  if (!s) return ''
  return [
    s.distance_m != null && `${num(s.distance_m / 1000, 1)} km`,
    s.goals ? t('football.nGoals', s.goals) : null,
    (s.time_in_goal_s ?? 0) > 600 && t('football.players.oftenInGoal'),
  ]
    .filter(Boolean)
    .join(' · ')
}
const saveSummary = computed(
  () =>
    [
      changed.value.length && t('football.players.toSave', changed.value.length),
      tagged.value && t('football.players.said', tagged.value),
    ]
      .filter(Boolean)
      .join(' · ') || t('football.players.waiting'),
)
const tab = (name: string, arg?: string) => ({
  name: 'football-match',
  params: { id: props.match, tab: name, ...(arg ? { arg } : {}) },
})
</script>

<template>
  <div class="fb">
    <div class="spread">
      <div class="stack">
        <h2>{{ t('football.players.title') }}</h2>
        <small>{{ t('football.players.help') }}</small>
      </div>
      <RouterLink class="btn primary" :to="tab('tag')">▶ {{ t('football.analysis.tagOnVideo') }}</RouterLink>
    </div>
    <p v-if="info && !roster.length" class="notice">
      {{ t('football.players.tip') }} <RouterLink :to="tab('analysis')">{{ t('football.tabs.analysis') }}</RouterLink>
    </p>

    <div v-if="players?.length" class="panel summary">
      <div class="spread">
        <b>{{ t('football.players.named', { n: named, total: players.length }) }}</b>
        <div class="seg sm" role="group" :aria-label="t('football.show')">
          <button :class="{ on: only === 'all' }" @click="only = 'all'">{{ t('football.all') }}</button>
          <button :class="{ on: only === 'todo' }" @click="only = 'todo'">
            {{ t('football.players.todo', { n: players.length - named }) }}
          </button>
        </div>
      </div>
      <div class="progress thin"><div :style="{ width: `${(100 * named) / players.length}%` }"></div></div>
      <small class="muted">
        {{ t('football.players.doubt') }}
        <RouterLink :to="tab('questions')">{{ t('football.tabs.questions') }}</RouterLink>.
        {{ t('football.players.mixed') }}
      </small>
    </div>

    <p v-if="duplicates.length" class="notice">
      {{ t('football.players.duplicates', { names: duplicates.join(', ') }) }}
    </p>
    <div v-if="outcome && !running" class="notice stack" role="status">
      <span v-if="!outcome.left">{{ t('football.players.savedAll') }}</span>
      <template v-else>
        <span>{{ t('football.players.leftAfter', { n: outcome.left }, outcome.left) }}</span>
        <button v-if="only === 'all'" class="btn ghost sm" @click="only = 'todo'">
          {{ t('football.players.todo', { n: outcome.left }) }}
        </button>
      </template>
      <span v-if="outcome.lost.length">{{ t('football.players.lost', { names: outcome.lost.join(', ') }) }}</span>
    </div>
    <ColourGroups v-if="info" :match="match" :teams="info.teams" :busy="running" @started="follow" />
    <p v-if="error" class="error-box">{{ error }}</p>
    <div v-if="job && !running" class="notice">
      <template v-if="job.state === 'done'">
        {{ t('football.players.done') }}
        <RouterLink :to="tab('questions')">{{ t('football.tabs.questions') }}</RouterLink>
      </template>
      <template v-else-if="job.state === 'cancelled'">{{ t('football.players.cancelled') }}</template>
      <template v-else>{{ t('football.failed', { msg: job.error }) }}</template>
    </div>
    <SlowLoading v-if="!players && !error" :label="t('football.players.loading')" />
    <p v-if="players && !players.length" class="notice">
      {{ t('football.players.none') }} <RouterLink :to="tab('analysis')">{{ t('football.tabs.analysis') }}</RouterLink>
    </p>

    <section v-for="g in groups" :key="g.id" class="team">
      <div class="spread">
        <h3><span class="dot" :style="{ background: g.colour }"></span> {{ g.name }}</h3>
        <small>
          {{ t('football.players.namedShort', { n: g.named, total: g.total })
          }}<template v-if="expected(g.id)"> · {{ t('football.players.expected', { n: expected(g.id) }) }}</template>
        </small>
      </div>
      <p v-if="!g.players.length" class="muted">{{ t('football.players.allNamed') }}</p>
      <div class="cards">
        <article
          v-for="p in g.players"
          :key="p.id"
          class="panel player"
          :class="{ done: typed(p.id), changed: (p.name || '') !== typed(p.id) }"
        >
          <div class="thumbs">
            <button
              v-for="v in p.views"
              :key="v.picture"
              class="thumb"
              :class="{ on: isPicking(p, v), said: v.said }"
              :aria-label="t('football.players.sayWho', { time: clock(v.time) })"
              @click="pickView(p, v)"
            >
              <img :src="v.picture" loading="lazy" alt="" />
              <span v-if="v.said" class="said">✓ {{ whoLabel(v.said) }}</span>
            </button>
          </div>
          <div v-if="picking?.player === p.id" class="picker">
            <div class="spread">
              <small
                ><b>{{ t('football.players.whoIsThis') }}</b> ({{ clock(picking.view.time) }})</small
              >
              <RouterLink
                class="small"
                :to="tab('tag', `${picking.view.camera}@${picking.view.time}@${picking.view.track}`)"
              >
                ▶ {{ t('football.players.seeOnVideo') }}
              </RouterLink>
            </div>
            <div v-for="x in byTeam(p)" :key="x.id" class="row quick">
              <span class="dot" :style="{ background: x.colour }"></span>
              <button
                v-for="r in x.players"
                :key="r.name"
                class="btn sm"
                :disabled="busy"
                :class="{ primary: picking.view.said === r.name }"
                @click="tagView(r.name)"
              >
                {{ r.name }}
              </button>
              <button
                class="btn sm ghost"
                :disabled="busy"
                :class="{ primary: picking.view.said === `@${x.id}` }"
                @click="tagView(`@${x.id}`)"
              >
                {{ t('football.tag.someoneOf', { team: x.name }) }}
              </button>
            </div>
            <div class="row quick">
              <input
                v-model="other"
                type="text"
                class="grow"
                :placeholder="t('football.tag.otherName')"
                :aria-label="t('football.tag.otherName')"
                @keyup.enter="other.trim() && tagView(other.trim())"
              />
              <button class="btn sm" :disabled="busy || !other.trim()" @click="tagView(other.trim())">OK</button>
            </div>
            <div class="row quick">
              <button
                class="btn sm"
                :disabled="busy"
                :class="{ primary: picking.view.said === '@none' }"
                @click="tagView('@none')"
              >
                {{ t('football.tag.notAPlayer') }}
              </button>
              <button v-if="picking.view.said" class="btn sm danger" :disabled="busy" @click="tagView('')">
                {{ t('football.tag.erase') }}
              </button>
              <button class="btn sm ghost" @click="picking = null">{{ t('football.close') }}</button>
            </div>
          </div>
          <div class="spread">
            <small>
              <b>{{ p.id }}</b><template v-if="p.role === 'goalkeeper'"> · {{ t('football.card.goalkeeper') }}</template
              ><template v-if="facts(p)"> · {{ facts(p) }}</template>
            </small>
            <small class="muted">{{ p.cameras.join(' + ') }}</small>
          </div>
          <input
            v-model="names[p.id]"
            type="text"
            :placeholder="t('football.players.firstNameOf', { id: p.id })"
            autocomplete="off"
            :aria-label="t('football.players.firstNameOf', { id: p.id })"
          />
          <!-- the room of the suggested names is kept once a name is typed: the cards below do not jump -->
          <div class="row quick names">
            <template v-if="!typed(p.id)">
              <button v-for="r in free(p)" :key="r.name" class="btn sm" @click="names[p.id] = r.name">
                {{ r.name }}
              </button>
            </template>
          </div>
        </article>
      </div>
    </section>

    <div v-if="changed.length || tagged || pending || running" class="savebar" :class="{ working: running }">
      <div v-if="running && job" class="stack work" role="status" aria-live="polite">
        <div class="spread">
          <b>{{ t('football.players.recomputing') }}</b>
          <span>{{ Math.round(100 * share) }} %</span>
        </div>
        <div class="progress thin"><div :style="{ width: `${100 * share}%` }"></div></div>
        <small v-if="current">
          {{
            t('football.players.stepOf', {
              n: Math.min(stepsDone + 1, job.steps.length),
              total: job.steps.length,
              label: current.label,
            })
          }}
        </small>
        <small class="muted">
          <template v-if="joined">{{ t('football.players.joined') }} </template>{{ t('football.players.keepsGoing') }}
        </small>
      </div>
      <span v-else>{{ saveSummary }}</span>
      <button v-if="running" class="btn danger sm" @click="cancel">■ {{ t('football.analysis.stop') }}</button>
      <button v-else class="btn primary go" @click="save">
        {{ changed.length ? t('football.colourGroups.save') : t('football.players.recompute') }}
      </button>
    </div>
  </div>
</template>

<style scoped>
.summary {
  gap: 10px;
}
.team {
  display: grid;
  gap: 12px;
}
.team h3 {
  display: flex;
  align-items: center;
  gap: 8px;
}
.player {
  gap: 10px;
  transition: border-color 0.15s;
}
.player.done {
  border-color: rgba(92, 242, 166, 0.4);
}
.player.changed {
  border-color: var(--accent);
}
.quick {
  gap: 6px;
}
.names {
  min-height: 30px;
}
.thumb {
  position: relative;
  flex: none;
  display: grid;
  place-items: center;
  min-width: 68px;
  padding: 0;
  border: 2px solid transparent;
  border-radius: var(--radius);
  background: var(--panel-2);
  cursor: pointer;
}
.thumb img {
  display: block;
}
.thumb:hover,
.thumb.on {
  border-color: var(--accent);
}
.thumb.said {
  border-color: rgba(92, 242, 166, 0.6);
}
.thumb .said {
  position: absolute;
  left: 4px;
  right: 4px;
  bottom: 4px;
  padding: 2px 4px;
  border-radius: 4px;
  background: rgba(0, 0, 0, 0.72);
  color: #ffffff;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.2;
  text-align: center;
  overflow-wrap: anywhere;
}
.picker {
  display: grid;
  gap: 8px;
  padding: 10px;
  border-radius: var(--radius);
  border: 1px solid var(--accent);
  background: var(--panel-2);
}
.grow {
  flex: 1;
  min-width: 0;
}
.savebar {
  position: sticky;
  bottom: 12px;
  z-index: 15;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 10px 12px 10px 16px;
  border-radius: var(--radius);
  background: #04121c;
  border: 1px solid var(--accent);
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
}
.savebar.working {
  align-items: flex-end;
}
.savebar .work {
  flex: 1;
  gap: 6px;
  min-width: 0;
}
.go {
  min-width: 190px;
}
</style>
