<script setup lang="ts">
// A volleyball match: its name, where it stands, a running job with its progress whatever the tab, then the
// tabs: the analysis (the rallies checked on the video), the court marked on the views, the video with its HUD,
// the statistics, the coach's advice, the highlights, the 3D replay, the export. Looks again every few seconds
// while something runs; the results are read here once and shared with the tabs.
import { timeLeft } from '../../lib/left'
import { computed, defineAsyncComponent, onMounted, onUnmounted, provide, ref, watch, type Component } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import MatchHead from '../../components/match/MatchHead.vue'
import MatchTabs from '../../components/match/MatchTabs.vue'
import '../volleyball.css'
import { rememberSport, shownSport } from '../../lib/sports'
import { api, isRunning, ralliesOf, share, TEAMS, type MatchInfo } from '../lib/api'
import { HOME, SPORT } from '../lib/engine'
import { longDate, teamName } from '../lib/format'
import { provideResults } from '../lib/results'
import AnalysisTab from './AnalysisTab.vue'
import CoachTab from './CoachTab.vue'
import CourtTab from './CourtTab.vue'
import LineupTab from './LineupTab.vue'
import ExportTab from './ExportTab.vue'
import HighlightsTab from './HighlightsTab.vue'
import StatsTab from './StatsTab.vue'
import VideoTab from './VideoTab.vue'
import HudTab from './HudTab.vue'

type Tab = 'analysis' | 'court' | 'lineup' | 'hud' | 'video' | 'stats' | 'coach' | 'highlights' | 'replay' | 'export'
const { t } = useI18n()
const route = useRoute()
const match = computed(() => String(route.params.id))
// the 3D tab comes with three.js: read only when it is opened
const ReplayTab = defineAsyncComponent(() => import('./ReplayTab.vue'))
const TABS: Tab[] = ['analysis', 'court', 'lineup', 'hud', 'video', 'stats', 'coach', 'highlights', 'replay', 'export']
const VIEWS: Record<Tab, Component> = {
  analysis: AnalysisTab,
  court: CourtTab,
  lineup: LineupTab,
  hud: HudTab,
  video: VideoTab,
  stats: StatsTab,
  coach: CoachTab,
  highlights: HighlightsTab,
  replay: ReplayTab,
  export: ExportTab,
}
const tab = computed<Tab>(() => {
  const asked = String(route.params.tab || 'analysis') as Tab
  return asked in VIEWS && (asked !== 'lineup' || info.value?.engine !== 'va') ? asked : 'analysis'
})
const arg = computed(() => (route.params.arg ? String(route.params.arg) : undefined))

const info = ref<MatchInfo | null>(null)
const missing = ref('')
const results = provideResults(() => match.value)
let timer: number | undefined

async function load() {
  try {
    info.value = await api.match(match.value)
    missing.value = ''
  } catch (e) {
    if (!info.value) missing.value = (e as Error).message
  }
  clearTimeout(timer)
  timer = window.setTimeout(load, isRunning(info.value?.job) ? 2000 : 12000)
}
// the tabs tell when they changed the match (a court marked, an analysis started), and get it from here
provide('reload', load)
onMounted(load)
watch(match, () => {
  info.value = null
  results.set(null)
  load()
})
onUnmounted(() => {
  clearTimeout(timer)
  shownSport.value = null
  document.title = 'NitoMatch'
})

// the match's version (vA or vB) is the sport shown in the header, and its list is where "back" goes
const version = computed(() => info.value?.engine ?? 'vb')
watch(
  () => info.value?.engine,
  (engine) => {
    if (!engine) return
    shownSport.value = SPORT[engine]
    rememberSport(SPORT[engine])
  },
)
// vA follows the players with bokc's tracker: no line-up to give it
const tabs = computed(() => TABS.filter((name) => name !== 'lineup' || version.value === 'vb'))

const running = computed(() => isRunning(info.value?.job))
const done = computed(() => share(info.value?.job))
// the results follow the match: read when it is analysed, again when a job ends, a court is marked, or what
// was said of the match changes (the net, a team's name, a player's)
const stamp = computed(() =>
  info.value
    ? [
        info.value.status,
        running.value,
        info.value.views.map((v) => `${v.id}:${v.marked}:${v.rms_px}`).join(),
        info.value.court.kind,
        String(info.value.court.net),
        JSON.stringify(info.value.teams),
        JSON.stringify(info.value.players),
      ].join('|')
    : '',
)
watch(stamp, () => {
  if (!info.value) return
  if (info.value.status === 'analysed') results.load()
  else results.set(null)
})

const toMark = computed(() => (info.value?.views || []).filter((v) => !v.marked).length)
const marked = computed(() => (info.value?.views || []).some((v) => v.marked))
const doubtful = computed(
  () => ralliesOf(results.doc.value).filter((r) => !r.ignored && !r.confident && !r.reviewed).length,
)
watch([running, done, info], () => {
  const name = info.value?.name
  document.title =
    running.value && name
      ? `${Math.round(done.value * 100)} % · ${name} · NitoMatch`
      : name
        ? `${name} · NitoMatch`
        : 'NitoMatch'
})
const to = (name: Tab) => ({ name: 'volleyball-match', params: { id: match.value, tab: name } })
const kicker = computed(() => {
  if (!info.value) return ''
  if (running.value)
    return t(info.value.job?.kind === 'video' ? 'volleyball.header.rendering' : 'volleyball.header.running')
  return t(`volleyball.header.${info.value.status}`)
})
/** what to do next, and the tab where it is done */
const next = computed<{ tab: Tab; what: string } | null>(() => {
  if (!info.value) return null
  if (!marked.value) return { tab: 'court', what: 'mark' }
  if (running.value) return null
  if (info.value.status !== 'analysed') return { tab: 'analysis', what: 'analyse' }
  if (doubtful.value) return { tab: 'analysis', what: 'check' }
  return tab.value === 'stats' ? { tab: 'coach', what: 'coach' } : { tab: 'stats', what: 'stats' }
})
const count = (name: Tab) => (name === 'court' ? toMark.value : name === 'analysis' ? doubtful.value : null)
</script>

<template>
  <main class="container vb" :class="{ wide: tab === 'analysis' || tab === 'highlights' }">
    <div v-if="missing" class="error-box">{{ missing }}</div>
    <MatchHead
      :back="{ name: HOME[version] }"
      :back-label="t('volleyball.back')"
      :kicker="info ? `${t(`volleyball.engine.${version}.name`)} · ${kicker}` : kicker"
      :title="info?.name || match"
    >
      <template v-if="info" #sub>
        {{ longDate(info.date) || t('volleyball.noDate') }} ·
        <template v-for="(team, k) in TEAMS" :key="team">
          <template v-if="k"> – </template>{{ teamName(info.teams, team) }}
        </template>
      </template>
      <RouterLink v-if="next" class="btn primary next" :class="{ hidden: next.tab === tab }" :to="to(next.tab)">
        {{ t(`volleyball.next.${next.what}`) }} →
      </RouterLink>
    </MatchHead>

    <RouterLink v-if="running && info?.job" class="running" :to="to(info.job.kind === 'video' ? 'video' : 'analysis')">
      <div class="spread">
        <b>{{
          t(info.job.kind === 'video' ? 'volleyball.header.jobVideo' : 'volleyball.header.jobRunning', {
            pct: Math.round(done * 100),
          })
        }}</b>
        <small>{{ timeLeft(info.job.left, t) }} {{ t('volleyball.header.canClose') }}</small>
      </div>
      <div class="progress thin"><div :style="{ width: `${Math.round(done * 100)}%` }"></div></div>
    </RouterLink>

    <MatchTabs
      :tabs="tabs.map((name) => ({ id: name, label: t(`volleyball.tabs.${name}`), to: to(name), count: count(name) }))"
      :active="tab"
      :label="t('volleyball.header.tabs')"
    />

    <component :is="VIEWS[tab]" v-if="info" :key="match + tab" :match="match" :info="info" :arg="arg" />
    <p v-else-if="!missing" class="muted">{{ t('volleyball.loading') }}</p>
  </main>
</template>

<style scoped>
.next.hidden {
  visibility: hidden;
}
.running {
  display: grid;
  gap: 8px;
  padding: 10px 14px;
  border: 1px solid var(--accent);
  border-radius: var(--radius);
  background: rgba(79, 216, 255, 0.06);
  color: inherit;
}
</style>
