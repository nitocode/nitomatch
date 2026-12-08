<script setup lang="ts">
// The match report as it will be exported: the chosen sections, for the chosen players, on white with the light
// chart colours. The Export tab makes the files from this very drawing (lib/report.ts).
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { PlayerStats, Results } from '../lib/api'
import { playerCard } from '../lib/card'
import { METRICS, clock, metric as metricOf, metricLabel, num, withUnit, type Metric } from '../lib/format'
import { shortLabels } from '../lib/pitch'
import { REPORT_CSS, SECTIONS } from '../lib/report'
import { LIGHT } from '../lib/theme'
import BarChart from './BarChart.vue'
import Heatmap from './Heatmap.vue'
import MatchSummary from './MatchSummary.vue'
import MatchTimeline from './MatchTimeline.vue'
import PassMap from './PassMap.vue'
import ZonesChart from './ZonesChart.vue'

const props = defineProps<{
  /** api.results: {match (match.json), timeline, name, date, teams} */
  data: Results
  /** section ids */
  sections: string[]
  /** the chosen players (match.json entries, stats with derived values) */
  players: PlayerStats[]
  title: string
  subtitle?: string
  /** metric keys for the rankings */
  metrics: string[]
}>()
const { t } = useI18n()
const root = ref<HTMLElement | null>(null)
/** full-size player cards */
const cards = ref<{ name: string; canvas: HTMLCanvasElement }[]>([])
defineExpose({ root, cards })

onMounted(() => {
  // the report's look, once for the page (the exported files carry it too)
  if (!document.getElementById('nitomatch-report-css')) {
    const style = document.createElement('style')
    style.id = 'nitomatch-report-css'
    style.textContent = REPORT_CSS
    document.head.appendChild(style)
  }
})

const doc = computed(() => props.data.match)
const teams = computed(() => props.data.teams || [])
const all = computed(() => doc.value.players || [])
const short = computed(() => shortLabels(Object.fromEntries(all.value.map((p) => [p.id, p]))))
const label = (p: { id: string; name?: string | null } | undefined) =>
  p?.name || (p ? short.value[p.id] : '') || p?.id || '?'
const labelOf = (id: string) => label(all.value.find((p) => p.id === id) || { id })
const teamName = (id: string | null | undefined) => teams.value.find((x) => x.id === id)?.name || t('football.noTeam')
const teamIndex = (id: string | null | undefined) => teams.value.findIndex((x) => x.id === id)
const colourOf = (id: string | null | undefined) => LIGHT.series[teamIndex(id)] || LIGHT.muted
const has = (id: string) => props.sections.includes(id)
const order = computed(() => SECTIONS.filter((s) => has(s.id) && s.id !== 'header'))
const ballDone = computed(() => all.value.some((p) => p.stats.passes != null))
const sectionLabel = (id: string) => t(`football.report.section.${id}.label`)

const events = computed(() => doc.value.events || [])
const goals = computed(() => events.value.filter((e) => e.type === 'goal'))
const teamCounts = computed(() => (doc.value.teams || []).map((x) => ({ ...x, name: x.name || teamName(x.id) })))
const score = computed(() => teamCounts.value.slice(0, 2))
const pitch = computed(() => doc.value.match.pitch)
const timeline = computed(() => props.data.timeline)
const duration = computed(() => {
  const tl = timeline.value
  const buckets = Math.max(0, ...Object.values(tl?.players || {}).map((p) => p.distance_by_bucket?.length || 0))
  return Math.max(buckets * (tl?.bucket_s || 30), ...events.value.map((e) => e.t + 5), 60)
})
/** where the goals come from (match.json `goals_from`), as a sentence */
const GOALS_FROM: Record<string, string> = {
  'match file': 'matchFile',
  scoreboard: 'scoreboard',
  'kick-offs': 'kickoffs',
  net: 'net',
  ball: 'ball',
  'known score': 'knownScore',
}
const goalsFrom = computed(() =>
  (doc.value.match.goals_from || '')
    .split(' + ')
    .filter(Boolean)
    .map((k) => (GOALS_FROM[k] ? t(`football.goalsFrom.${GOALS_FROM[k]}`) : k))
    .join(', '),
)

const rankings = computed(() =>
  props.metrics.map(metricOf).filter((m): m is Metric => !!m && (ballDone.value || !m.ball)),
)
const barRows = (m: Metric) =>
  props.players.map((p) => ({ id: p.id, label: label(p), value: p.stats[m.key], team: p.team }))
const zoneRows = computed(() =>
  props.players.map((p) => ({ id: p.id, label: label(p), zones: timeline.value?.players?.[p.id]?.zones_s || [] })),
)
const passesOf = (team: string) => events.value.filter((e) => e.type === 'pass' && e.team === team)
const tiles = computed(() =>
  teams.value.map((team) => {
    const mine = all.value.filter((p) => p.team === team.id)
    const fastest = [...mine].sort((a, b) => (b.stats.top_speed_kmh || 0) - (a.stats.top_speed_kmh || 0))[0]
    return {
      team,
      colour: colourOf(team.id),
      distance: mine.reduce((s, p) => s + (p.stats.distance_m || 0), 0),
      sprints: mine.reduce((s, p) => s + (p.stats.sprints || 0), 0),
      fastest,
    }
  }),
)
const columns = computed(() => METRICS.filter((m) => ballDone.value || !m.ball))
const LISTED = ['goal', 'shot', 'save', 'interception']
const actions = computed(() => events.value.filter((e) => LISTED.includes(e.type)))
const sources = computed(() => (doc.value.match.sources || []).length || 1)
const defs = computed(
  () =>
    (doc.value.definitions || {}) as { sprint_kmh?: number; sprint_min_s?: number; events?: { possession_m?: number } },
)

// full-size player cards (1080 x 1350), and small copies for the page
const cardImages = ref<{ name: string; src: string }[]>([])
async function drawCards() {
  if (!has('cards')) {
    cards.value = []
    cardImages.value = []
    return
  }
  await nextTick()
  cards.value = props.players.map((p) => ({
    name: label(p),
    canvas: playerCard({
      player: p,
      teamName: teamName(p.team),
      teamColour: colourOf(p.team),
      matchName: props.title,
      matchDate: props.data.date || doc.value.match.date,
      pitch: pitch.value,
    }),
  }))
  cardImages.value = cards.value.map((c) => ({ name: c.name, src: c.canvas.toDataURL('image/png') }))
}
watch(() => [props.players, props.sections, props.title], drawCards, { immediate: true, deep: true })
</script>

<template>
  <div ref="root" class="report">
    <header v-if="has('header')" class="r-head" data-section="header" :data-title="sectionLabel('header')">
      <span class="r-brand">NitoMatch · {{ t('football.report.brand') }}</span>
      <h1>{{ title }}</h1>
      <p v-if="subtitle" class="r-sub">{{ subtitle }}</p>
      <div v-if="score.length === 2 && score[0].goals != null" class="r-score">
        <span>{{ score[0].name }}</span><b>{{ score[0].goals }} – {{ score[1].goals }}</b
        ><span>{{ score[1].name }}</span>
      </div>
      <p v-if="goalsFrom" class="r-note">{{ t('football.report.goalsNote', { from: goalsFrom }) }}</p>
    </header>

    <section v-for="s in order" :key="s.id" class="r-section" :data-section="s.id" :data-title="sectionLabel(s.id)">
      <h2>{{ sectionLabel(s.id) }}</h2>
      <p v-if="s.ball && !ballDone" class="r-empty">{{ t('football.report.notComputed') }}</p>

      <template v-else-if="s.id === 'summary'"
        ><MatchSummary :teams="teamCounts" :players="all" :look="LIGHT"
      /></template>

      <template v-else-if="s.id === 'timeline'">
        <MatchTimeline :events="events" :teams="teams" :duration="duration" :label="labelOf" :look="LIGHT" />
      </template>

      <template v-else-if="s.id === 'goals'">
        <p v-if="!goals.length" class="r-empty">{{ t('football.report.noGoal') }}</p>
        <div v-else class="r-wrap">
          <table class="r-table">
            <thead>
              <tr>
                <th>{{ t('football.report.minute') }}</th>
                <th>{{ t('football.team') }}</th>
                <th>{{ t('football.report.scorer') }}</th>
                <th>{{ t('football.report.assist') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(g, k) in goals" :key="k">
                <td>{{ clock(g.t) }}</td>
                <td><span class="r-dot" :style="{ background: colourOf(g.team) }"></span> {{ teamName(g.team) }}</td>
                <td>
                  {{ g.player ? labelOf(g.player) : '–' }}{{ g.own_goal ? ` ${t('football.report.ownGoal')}` : '' }}
                </td>
                <td>{{ g.assist ? labelOf(g.assist) : '–' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>

      <div v-else-if="s.id === 'teams'" class="r-grid two">
        <div v-for="tile in tiles" :key="tile.team.id" class="r-tile">
          <h3><span class="r-dot" :style="{ background: tile.colour }"></span>{{ tile.team.name }}</h3>
          <div class="r-kpis">
            <div>
              <small>{{ t('football.metric.distance_m') }}</small><b>{{ num(tile.distance / 1000, 1) }} km</b>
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
        </div>
      </div>

      <div v-else-if="s.id === 'ranking'" class="r-grid two">
        <figure v-for="m in rankings" :key="m.key" class="r-figure">
          <figcaption>{{ metricLabel(m.key) }}</figcaption>
          <BarChart :rows="barRows(m)" :teams="teams" :metric="m" :look="LIGHT" />
        </figure>
        <p v-if="!rankings.length" class="r-empty">{{ t('football.report.noRanking') }}</p>
      </div>

      <template v-else-if="s.id === 'zones'"><ZonesChart :rows="zoneRows" :look="LIGHT" /></template>

      <div v-else-if="s.id === 'passmap'" class="r-grid two">
        <figure v-for="team in teams" :key="team.id" class="r-figure">
          <figcaption>{{ team.name }}</figcaption>
          <PassMap
            :passes="passesOf(team.id)"
            :pitch="pitch"
            :colour-of="colourOf"
            :label="labelOf"
            :width="560"
            :look="LIGHT"
          />
        </figure>
      </div>

      <div v-else-if="s.id === 'heatmaps'" class="r-grid two">
        <figure v-for="p in players.filter((q) => q.heatmap)" :key="p.id" class="r-figure">
          <figcaption>
            {{ label(p) }} <small>· {{ teamName(p.team) }}</small>
          </figcaption>
          <Heatmap :share="p.heatmap?.share" :pitch="pitch" :width="480" :look="LIGHT" />
        </figure>
      </div>

      <div v-else-if="s.id === 'cards'" class="r-cards">
        <img
          v-for="card in cardImages"
          :key="card.name"
          :src="card.src"
          :alt="t('football.report.cardOf', { name: card.name })"
        />
      </div>

      <div v-else-if="s.id === 'table'" class="r-wrap">
        <table class="r-table">
          <thead>
            <tr>
              <th>{{ t('football.player') }}</th>
              <th>{{ t('football.team') }}</th>
              <th v-for="m in columns" :key="m.key" class="n">{{ metricLabel(m.key) }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="p in players" :key="p.id">
              <td>
                <b>{{ label(p) }}</b>{{ p.role === 'goalkeeper' ? ` (${t('football.card.goalkeeper')})` : '' }}
              </td>
              <td>{{ teamName(p.team) }}</td>
              <td v-for="m in columns" :key="m.key" class="n">{{ withUnit(p.stats[m.key], m) }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div v-else-if="s.id === 'actions'" class="r-wrap">
        <table class="r-table">
          <thead>
            <tr>
              <th>{{ t('football.report.minute') }}</th>
              <th>{{ t('football.report.action') }}</th>
              <th>{{ t('football.team') }}</th>
              <th>{{ t('football.player') }}</th>
              <th>{{ t('football.report.detail') }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(e, k) in actions" :key="k">
              <td>{{ clock(e.t) }}</td>
              <td>{{ t(`football.action.${e.type}`) }}</td>
              <td>{{ teamName(e.team) }}</td>
              <td>{{ e.player ? labelOf(e.player) : '–' }}</td>
              <td>
                {{
                  e.type === 'shot'
                    ? t(e.on_target ? 'football.report.onTarget' : 'football.report.offTarget')
                    : e.type === 'goal' && e.assist
                      ? t('football.report.assistBy', { who: labelOf(e.assist) })
                      : ''
                }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div v-else-if="s.id === 'method'" class="r-method">
        <p>
          {{ t('football.report.method.source', { cameras: t('football.nCameras', sources) }) }}
          {{ t('football.report.method.pitch', { length: num(pitch.length_m), width: num(pitch.width_m) })
          }}{{ pitch.size_estimated ? ` ${t('football.report.method.estimated')}` : '' }}.
        </p>
        <p>{{ t('football.report.method.speed', { kmh: defs.sprint_kmh ?? 18, s: defs.sprint_min_s ?? 1 }) }}</p>
        <p>{{ t('football.report.method.actions', { m: num(defs.events?.possession_m ?? 1.2) }) }}</p>
        <p v-if="goalsFrom">{{ t('football.report.method.goals', { from: goalsFrom }) }}</p>
      </div>
    </section>

    <footer class="r-foot">
      <span>{{ t('football.report.footer') }}</span>
      <span>nitomatch.com</span>
    </footer>
  </div>
</template>
