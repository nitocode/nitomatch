<script setup lang="ts">
// The results of a match: the match at a glance, the actions to check, the rankings, the charts and every number.
// An image downloaded or shared carries its title, the match and the filters in force.
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import ActionsList from '../components/ActionsList.vue'
import BarChart from '../components/BarChart.vue'
import ExportButtons from '../components/ExportButtons.vue'
import Heatmap from '../components/Heatmap.vue'
import LineChart from '../components/LineChart.vue'
import MatchSummary from '../components/MatchSummary.vue'
import MatchTimeline from '../components/MatchTimeline.vue'
import PassMap from '../components/PassMap.vue'
import ZonesChart from '../components/ZonesChart.vue'
import { api, followJob, isRunning, type Job, type PlayerStats, type Results } from '../lib/api'
import { playerCard } from '../lib/card'
import { canvasToBlob, downloadJson, svgToCanvas, titled } from '../../lib/exporting'
import { METRICS, derived, longDate, metric as metricOf, metricLabel, num, withUnit } from '../lib/format'
import { shortLabels } from '../lib/pitch'
import { slug } from '../lib/report'
import { theme } from '../lib/theme'

const props = defineProps<{ match: string }>()
const { t } = useI18n()
const router = useRouter()
const data = ref<Results | null>(null)
const error = ref('')
const team = ref('all')
const keepers = ref(true)
const metricKey = ref('distance_m')
const compare = ref<string[]>([])
const heatId = ref('')
const cardId = ref('')
const sortKey = ref('distance_m')
type SvgChart = { svg: SVGSVGElement | null }
type CanvasChart = { canvas: HTMLCanvasElement | null }
const bars = ref<SvgChart | null>(null)
const zones = ref<SvgChart | null>(null)
const lines = ref<SvgChart | null>(null)
const timelineRef = ref<SvgChart | null>(null)
const summaryRef = ref<SvgChart | null>(null)
const heat = ref<CanvasChart | null>(null)
const passMap = ref<CanvasChart | null>(null)
const preview = ref<HTMLCanvasElement | null>(null)

const all = computed(() => data.value?.match.players || [])
const teams = computed(() => data.value?.teams || [])
// the actions (step events): counts per team and the list; null stats = not computed yet
const ballDone = computed(() => all.value.some((p) => p.stats.passes != null))
let tableGroupSet = false
/** the table's columns */
const tableGroup = ref<'ball' | 'run' | 'all'>('run')
const columns = computed(() =>
  METRICS.filter((m) => tableGroup.value === 'all' || (tableGroup.value === 'ball') === !!m.ball),
)
function chooseGroup(g: 'ball' | 'run' | 'all', byHand = true) {
  tableGroup.value = g
  tableGroupSet ||= byHand
  if (!columns.value.some((m) => m.key === sortKey.value)) sortKey.value = columns.value[0].key
}

async function load() {
  try {
    const found = await api.results(props.match)
    for (const p of found.match.players) p.stats = derived(p.stats)
    data.value = found
    if (ballDone.value && !tableGroupSet) chooseGroup('ball', false)
    const ranked = [...found.match.players].sort((a, b) => (b.stats.distance_m ?? 0) - (a.stats.distance_m ?? 0))
    const ids = new Set(ranked.map((p) => p.id))
    if (!compare.value.length || !compare.value.every((id) => ids.has(id)))
      compare.value = ranked.slice(0, 3).map((p) => p.id)
    if (!ids.has(heatId.value)) heatId.value = ranked[0]?.id || ''
    if (!ids.has(cardId.value)) cardId.value = ranked[0]?.id || ''
  } catch (e) {
    error.value = (e as Error).message
  }
}
onMounted(load)

// answers saved since the last computation: recomputed when the owner wants
const recomputeJob = ref<Job | null>(null)
const recomputing = computed(() => isRunning(recomputeJob.value))
let stopFollow: (() => void) | null = null
onUnmounted(() => stopFollow?.())
async function recompute() {
  error.value = ''
  try {
    recomputeJob.value = await api.recompute(props.match)
    stopFollow = followJob(recomputeJob.value.id, async (j) => {
      recomputeJob.value = j
      if (j.state === 'done') await load()
      else if (j.state === 'failed') error.value = j.error || ''
    })
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function cancelRecompute() {
  if (!recomputeJob.value) return
  try {
    recomputeJob.value = await api.cancel(recomputeJob.value.id)
  } catch (e) {
    error.value = (e as Error).message
  }
}

// where the score comes from (match.json: match.goals_from), said under the score: how far to trust it
const GOALS_FROM: Record<string, string> = {
  'match file': 'matchFile',
  scoreboard: 'scoreboard',
  'kick-offs': 'kickoffs',
  net: 'net',
  ball: 'ballCheck',
  'known score': 'knownScore',
}
const goalsFrom = computed(() => {
  const from = data.value?.match.match.goals_from
  if (!from) return t('football.goalsFrom.estimated')
  const said = from
    .split(' + ')
    .map((k) => (GOALS_FROM[k] ? t(`football.goalsFrom.${GOALS_FROM[k]}`) : k))
    .join(', ')
  return t('football.goalsFrom.rest', { from: said })
})
const events = computed(() => data.value?.match.events || [])
const teamIndex = (id: string | null | undefined) => teams.value.findIndex((x) => x.id === id)
const teamName = (id: string | null | undefined) => teams.value.find((x) => x.id === id)?.name || t('football.noTeam')
const teamCounts = computed(() =>
  (data.value?.match.teams || []).map((x) => ({
    ...x,
    name: x.name || teams.value.find((u) => u.id === x.id)?.name || x.id,
  })),
)
// goals of the score given in the match file that the ball was never seen going in for: counted, not in the list
const unplaced = computed(() =>
  teamCounts.value
    .map((x) => ({
      name: x.name,
      n: (x.goals || 0) - events.value.filter((e) => e.type === 'goal' && e.team === x.id).length,
    }))
    .filter((x) => x.n > 0),
)
const timeline = computed(() => data.value?.timeline)
const bucket = computed(() => timeline.value?.bucket_s || 30)
const duration = computed(() => {
  const buckets = Math.max(
    0,
    ...Object.values(timeline.value?.players || {}).map((p) => p.distance_by_bucket?.length || 0),
  )
  return Math.max(buckets * bucket.value, ...events.value.map((e) => e.t + 5), 60)
})
/** pass map: all, a team id, or a player id */
const passOf = ref('all')
const passes = computed(() =>
  events.value.filter(
    (e) => e.type === 'pass' && (passOf.value === 'all' || e.team === passOf.value || e.player === passOf.value),
  ),
)
const colourOf = (id: string | null | undefined) => theme.value.series[teamIndex(id)] || theme.value.muted
const short = computed(() => shortLabels(Object.fromEntries(all.value.map((p) => [p.id, p]))))
const label = (p: Pick<PlayerStats, 'id' | 'name'>) => p.name || short.value[p.id] || p.id
const labelOf = (id: string) => {
  const p = all.value.find((q) => q.id === id)
  return p ? label(p) : id || '?'
}
const byId = (id: string) => all.value.find((p) => p.id === id)
// an action clicked: the video, a few seconds before
const seek = (s: number) =>
  router.push({ name: 'football-match', params: { id: props.match, tab: 'video', arg: Math.max(0, s - 5).toFixed(1) } })
const shown = computed(() =>
  all.value.filter(
    (p) => (team.value === 'all' || p.team === team.value) && (keepers.value || p.role !== 'goalkeeper'),
  ),
)
const metric = computed(() => metricOf(metricKey.value) ?? METRICS[0])
const pitch = computed(() => data.value?.match.match.pitch ?? null)

const tiles = computed(() =>
  teams.value.map((x) => {
    const mine = all.value.filter((p) => p.team === x.id)
    const fastest = [...mine].sort((a, b) => (b.stats.top_speed_kmh ?? 0) - (a.stats.top_speed_kmh ?? 0))[0]
    return {
      team: x,
      distance: mine.reduce((s, p) => s + (p.stats.distance_m || 0), 0),
      sprints: mine.reduce((s, p) => s + (p.stats.sprints || 0), 0),
      fastest,
    }
  }),
)
const barRows = computed(() =>
  shown.value.map((p) => ({ id: p.id, label: label(p), value: p.stats[metricKey.value], team: p.team })),
)
const zoneRows = computed(() =>
  shown.value.map((p) => ({ id: p.id, label: label(p), zones: timeline.value?.players?.[p.id]?.zones_s || [] })),
)
const lineSeries = computed(() =>
  compare.value
    .map(byId)
    .filter((p): p is PlayerStats => !!p)
    .map((p) => ({ id: p.id, label: label(p), values: timeline.value?.players?.[p.id]?.distance_by_bucket || [] })),
)
const heatPlayer = computed(() => byId(heatId.value))
const cardPlayer = computed(() => byId(cardId.value))
const table = computed(() =>
  [...shown.value].sort((a, b) => (b.stats[sortKey.value] ?? -1) - (a.stats[sortKey.value] ?? -1)),
)

function toggle(id: string) {
  const k = compare.value.indexOf(id)
  if (k >= 0) compare.value.splice(k, 1)
  else if (compare.value.length < 3) compare.value.push(id)
}

// the shareable card, previewed small
function card(): HTMLCanvasElement {
  const p = cardPlayer.value!
  return playerCard({
    player: p,
    teamName: teamName(p.team),
    teamColour: theme.value.series[Math.max(0, teamIndex(p.team))],
    matchName: data.value?.name || props.match,
    matchDate: longDate(data.value?.date || data.value?.match.match.date),
    pitch: pitch.value,
  })
}
async function drawPreview() {
  await nextTick()
  if (!preview.value || !cardPlayer.value) return
  const c = card()
  preview.value.width = c.width
  preview.value.height = c.height
  preview.value.getContext('2d')?.drawImage(c, 0, 0)
}
watch([cardPlayer, data], drawPreview)

// An image to keep or share carries its title (the stat of the ranking, the player of the heat map...) and, under
// it, the match and the filters in force: out of this page the chart alone says none of it.
const matchDay = computed(() => longDate(data.value?.date || data.value?.match.match.date))
const filtered = computed(() => [
  team.value !== 'all' ? teamName(team.value) : '',
  keepers.value ? '' : t('football.results.noKeepers'),
])
const framed = (canvas: HTMLCanvasElement, scale: number, title: string, more: string[] = []) =>
  canvasToBlob(
    titled(canvas, {
      title,
      scale,
      detail: [data.value?.name || props.match, matchDay.value, ...more].filter(Boolean).join(' · '),
      background: theme.value.surface,
      ink: theme.value.ink,
      ink2: theme.value.ink2,
    }),
  )
// in the template a chart's ref is the chart itself (Vue unwraps it): its exposed svg or canvas, read when the
// button is clicked
const svgImage = async (chart: SvgChart | null, title: string, more?: string[]) => {
  if (!chart?.svg) throw new Error(t('football.results.noChart'))
  return framed(await svgToCanvas(chart.svg, theme.value.surface), 2, title, more)
}
// a pitch is drawn 640 pixels wide whatever its size on the page: its title in proportion to the image, to be read
// on a phone too
const canvasImage = (chart: CanvasChart | null, title: string, more?: string[]) => {
  if (!chart?.canvas) throw new Error(t('football.results.noChart'))
  return framed(chart.canvas, Math.max(1, chart.canvas.width / 560), title, more)
}
const passesOf = computed(() =>
  passOf.value === 'all'
    ? ''
    : teams.value.some((x) => x.id === passOf.value)
      ? teamName(passOf.value)
      : labelOf(passOf.value),
)
const file = (what: string) => `nitomatch-${props.match}-${what}.png`
const rankingTitle = computed(() => `${t('football.results.ranking')} · ${metricLabel(metric.value.key)}`)
function exportJson() {
  if (!data.value) return
  downloadJson(
    {
      match: props.match,
      exported: new Date().toISOString(),
      filters: { team: team.value, goalkeepers: keepers.value },
      definitions: data.value.match.definitions,
      pitch: pitch.value,
      players: shown.value.map((p) => ({
        ...p,
        team_name: teamName(p.team),
        timeline: timeline.value?.players?.[p.id],
      })),
    },
    `nitomatch-${props.match}.json`,
  )
}
const analysis = computed(() => ({ name: 'football-match', params: { id: props.match, tab: 'analysis' } }))
</script>

<template>
  <div class="fb">
    <p v-if="error" class="error-box">
      {{ error }} — <RouterLink :to="analysis">{{ t('football.analysis.start') }}</RouterLink>
    </p>
    <div v-if="data?.pending || recomputing" class="notice spread">
      <span>{{ recomputing ? t('football.results.recomputing') : t('football.results.pending') }}</span>
      <button v-if="recomputing" class="btn danger sm act" @click="cancelRecompute">
        ■ {{ t('football.analysis.stop') }}
      </button>
      <button v-else class="btn sm primary act" @click="recompute">{{ t('football.results.recompute') }}</button>
    </div>
    <template v-if="data && pitch">
      <div class="spread">
        <div class="stack">
          <h2>{{ t('football.tabs.results') }}</h2>
          <small>
            {{ t('football.nPlayers', all.length) }} ·
            {{ t('football.results.pitch', { length: num(pitch.length_m), width: num(pitch.width_m) }) }}
            {{ pitch.size_estimated ? t('football.results.estimated') : '' }}
          </small>
        </div>
        <button class="btn" @click="exportJson">⬇ {{ t('football.results.json') }}</button>
      </div>

      <div class="row filters">
        <div class="seg sm" role="group" :aria-label="t('football.team')">
          <button :class="{ on: team === 'all' }" @click="team = 'all'">{{ t('football.all') }}</button>
          <button v-for="x in teams" :key="x.id" :class="{ on: team === x.id }" @click="team = x.id">
            {{ x.name }}
          </button>
        </div>
        <label class="check"><input v-model="keepers" type="checkbox" /> {{ t('football.results.keepers') }}</label>
      </div>

      <p v-if="!ballDone" class="notice">
        {{ t('football.results.noBall') }} <RouterLink :to="analysis">{{ t('football.tabs.analysis') }}</RouterLink>
      </p>
      <div v-else class="cards wide">
        <section class="panel hud">
          <header>
            <h3>{{ t('football.results.match') }}</h3>
            <small>{{ goalsFrom }}</small>
          </header>
          <MatchSummary ref="summaryRef" :teams="teamCounts" :players="all" />
          <p v-for="x in unplaced" :key="x.name" class="notice warn">
            {{ t('football.results.unplaced', { n: x.n, team: x.name }, x.n) }}
            <RouterLink :to="analysis">{{ t('football.tabs.analysis') }}</RouterLink>
          </p>
          <ExportButtons :make="() => svgImage(summaryRef, t('football.results.match'))" :filename="file('match')" />
        </section>
        <section class="panel">
          <header>
            <h3>{{ t('football.results.film') }}</h3>
            <small>{{ t('football.results.filmHelp') }}</small>
          </header>
          <MatchTimeline
            ref="timelineRef"
            :events="events"
            :teams="teams"
            :duration="duration"
            :label="labelOf"
            @seek="seek"
          />
          <ExportButtons :make="() => svgImage(timelineRef, t('football.results.film'))" :filename="file('film')" />
        </section>
        <section class="panel">
          <header>
            <h3>{{ t('football.results.actions') }}</h3>
            <small>{{ t('football.results.actionsHelp') }}</small>
          </header>
          <ActionsList :events="events" :teams="teams" :label="labelOf" @seek="seek" />
        </section>
        <section class="panel">
          <header>
            <h3>{{ t('football.passmap.title') }}</h3>
            <select v-model="passOf" class="pick" :aria-label="t('football.results.passesOf')">
              <option value="all">{{ t('football.results.allPasses') }}</option>
              <option v-for="x in teams" :key="x.id" :value="x.id">{{ x.name }}</option>
              <option v-for="p in all" :key="p.id" :value="p.id">{{ label(p) }}</option>
            </select>
          </header>
          <PassMap ref="passMap" :passes="passes" :pitch="pitch" :colour-of="colourOf" :label="labelOf" @seek="seek" />
          <ExportButtons
            :make="() => canvasImage(passMap, [t('football.passmap.title'), passesOf].filter(Boolean).join(' · '))"
            :filename="file('passes')"
          />
        </section>
      </div>

      <div class="cards">
        <article v-for="(tile, k) in tiles" :key="tile.team.id" class="panel tile">
          <div class="row">
            <span class="dot" :style="{ background: theme.series[k] }"></span>
            <h3>{{ tile.team.name }}</h3>
          </div>
          <div class="kpis">
            <div>
              <small>{{ t('football.results.totalDistance') }}</small><b>{{ num(tile.distance / 1000, 2) }} km</b>
            </div>
            <div>
              <small>{{ t('football.metric.sprints') }}</small><b>{{ tile.sprints }}</b>
            </div>
            <div>
              <small>{{ t('football.report.fastest') }}</small>
              <b>{{ tile.fastest ? `${num(tile.fastest.stats.top_speed_kmh)} km/h` : '–' }}</b>
              <small>{{ tile.fastest ? label(tile.fastest) : '' }}</small>
            </div>
          </div>
        </article>
      </div>

      <div class="cards wide">
        <section class="panel">
          <header>
            <h3>{{ t('football.results.ranking') }}</h3>
            <select v-model="metricKey" class="pick">
              <optgroup :label="t('football.results.running')">
                <option v-for="m in METRICS.filter((x) => !x.ball)" :key="m.key" :value="m.key">
                  {{ metricLabel(m.key) }}
                </option>
              </optgroup>
              <optgroup v-if="ballDone" :label="t('football.results.withBall')">
                <option v-for="m in METRICS.filter((x) => x.ball)" :key="m.key" :value="m.key">
                  {{ metricLabel(m.key) }}
                </option>
              </optgroup>
            </select>
          </header>
          <BarChart ref="bars" :rows="barRows" :teams="teams" :metric="metric" />
          <ExportButtons
            :make="() => svgImage(bars, rankingTitle, filtered)"
            :filename="file(metricKey)"
            :title="rankingTitle"
          />
        </section>

        <section class="panel">
          <header>
            <h3>{{ t('football.results.speed') }}</h3>
            <small>{{ t('football.results.speedHelp') }}</small>
          </header>
          <ZonesChart ref="zones" :rows="zoneRows" />
          <ExportButtons
            :make="() => svgImage(zones, t('football.results.speed'), filtered)"
            :filename="file('speed')"
          />
        </section>

        <section class="panel">
          <header>
            <h3>{{ t('football.results.overTime') }}</h3>
            <small>{{ t('football.results.overTimeHelp', { s: bucket }) }}</small>
          </header>
          <div class="row">
            <button
              v-for="p in all"
              :key="p.id"
              class="btn sm"
              :class="{ primary: compare.includes(p.id) }"
              :disabled="!compare.includes(p.id) && compare.length >= 3"
              @click="toggle(p.id)"
            >
              {{ label(p) }}
            </button>
          </div>
          <LineChart v-if="lineSeries.length" ref="lines" :series="lineSeries" :bucket="bucket" />
          <ExportButtons
            v-if="lineSeries.length"
            :filename="file('over-time')"
            :make="
              () => svgImage(lines, t('football.results.overTime'), [t('football.results.perSlice', { s: bucket })])
            "
          />
        </section>

        <section class="panel">
          <header>
            <h3>{{ t('football.heat.title') }}</h3>
            <select v-model="heatId" class="pick">
              <option v-for="p in all" :key="p.id" :value="p.id">{{ label(p) }}</option>
            </select>
          </header>
          <Heatmap v-if="heatPlayer?.heatmap" ref="heat" :share="heatPlayer.heatmap.share" :pitch="pitch" />
          <p v-else class="muted">{{ t('football.heat.none') }}</p>
          <ExportButtons
            v-if="heatPlayer?.heatmap"
            :make="() => canvasImage(heat, `${t('football.heat.title')} · ${heatPlayer ? label(heatPlayer) : ''}`)"
            :filename="file(`${slug(heatPlayer ? label(heatPlayer) : '')}-heatmap`)"
          />
        </section>

        <section class="panel">
          <header>
            <h3>{{ t('football.results.card') }}</h3>
            <select v-model="cardId" class="pick">
              <option v-for="p in all" :key="p.id" :value="p.id">{{ label(p) }}</option>
            </select>
          </header>
          <canvas ref="preview" class="preview" role="img" :aria-label="t('football.results.cardLabel')"></canvas>
          <ExportButtons
            v-if="cardPlayer"
            :make="() => canvasToBlob(card())"
            :filename="file(slug(label(cardPlayer)))"
            :title="`${label(cardPlayer)} · NitoMatch`"
          />
        </section>

        <section class="panel">
          <header>
            <h3>{{ t('football.results.compare') }}</h3>
            <small>{{ t('football.results.compareHelp') }}</small>
          </header>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th></th>
                  <th v-for="id in compare" :key="id" class="num">{{ labelOf(id) }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="m in METRICS.filter((x) => ballDone || !x.ball)" :key="m.key">
                  <td>{{ metricLabel(m.key) }}</td>
                  <td v-for="id in compare" :key="id" class="num">{{ withUnit(byId(id)?.stats[m.key], m) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section class="panel">
        <header>
          <div class="stack">
            <h3>{{ t('football.results.all') }}</h3>
            <small>{{ t('football.results.sortHelp') }}</small>
          </div>
          <div v-if="ballDone" class="seg sm" role="group" :aria-label="t('football.results.columns')">
            <button :class="{ on: tableGroup === 'ball' }" @click="chooseGroup('ball')">
              {{ t('football.results.ball') }}
            </button>
            <button :class="{ on: tableGroup === 'run' }" @click="chooseGroup('run')">
              {{ t('football.results.running') }}
            </button>
            <button :class="{ on: tableGroup === 'all' }" @click="chooseGroup('all')">
              {{ t('football.results.everything') }}
            </button>
          </div>
        </header>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{{ t('football.player') }}</th>
                <th>{{ t('football.team') }}</th>
                <th v-for="m in columns" :key="m.key" class="num" @click="sortKey = m.key">
                  {{ metricLabel(m.key) }}{{ sortKey === m.key ? ' ▾' : '' }}
                </th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="p in table" :key="p.id">
                <td>
                  <b>{{ label(p) }}</b>
                  <small v-if="p.role === 'goalkeeper'">{{ t('football.card.goalkeeper') }}</small>
                </td>
                <td><span class="dot" :style="{ background: colourOf(p.team) }"></span> {{ teamName(p.team) }}</td>
                <td v-for="m in columns" :key="m.key" class="num">{{ withUnit(p.stats[m.key], m) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </template>
    <p v-else-if="!error" class="muted">{{ t('football.loading') }}</p>
  </div>
</template>

<style scoped>
.pick {
  width: auto;
  min-height: 30px;
  padding: 0 8px;
  font-size: 14px;
}
.act {
  min-width: 150px;
}
.kpis {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}
.kpis div {
  display: grid;
  gap: 2px;
}
.kpis b {
  font-size: 22px;
  font-weight: 700;
}
@media (max-width: 480px) {
  .kpis b {
    font-size: 17px;
  }
}
.preview {
  width: 100%;
  max-width: 360px;
  height: auto;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  justify-self: center;
}
.filters {
  position: sticky;
  top: 56px;
  z-index: 5;
  background: var(--bg);
  padding: 6px 0;
}
</style>
