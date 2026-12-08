<script setup lang="ts">
// A football match: its name, its five steps (each a link), what to do next, a running analysis with its progress
// and the time left whatever the tab, then the tabs. Looks again every few seconds while something runs.
import { computed, onMounted, onUnmounted, ref, watch, type Component } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import MatchHead from '../../components/match/MatchHead.vue'
import MatchTabs from '../../components/match/MatchTabs.vue'
import { api, type MatchInfo, type Rate } from '../lib/api'
import { duration, longDate } from '../lib/format'
import { progress, remaining, type Tab } from '../lib/progress'
import '../football.css'
import AnalysisView from './AnalysisView.vue'
import CalibrateView from './CalibrateView.vue'
import ExportView from './ExportView.vue'
import PlayersView from './PlayersView.vue'
import QuestionsView from './QuestionsView.vue'
import ResultsView from './ResultsView.vue'
import TagView from './TagView.vue'
import VideoView from './VideoView.vue'

const { t } = useI18n()
const route = useRoute()
const match = computed(() => String(route.params.id))
// what is prepared, then the video (where the actions are checked and corrected), the results, and the export
const TABS: Tab[] = ['analysis', 'players', 'questions', 'video', 'results', 'export']
const VIEWS: Record<Tab, Component> = {
  analysis: AnalysisView,
  players: PlayersView,
  questions: QuestionsView,
  results: ResultsView,
  export: ExportView,
  video: VideoView,
  calibrate: CalibrateView, // no tab of its own: reached from the analysis
  tag: TagView, // ...and this one from the players
}
const tab = computed<Tab>(() => {
  const asked = String(route.params.tab || 'analysis') as Tab
  return asked in VIEWS ? asked : 'analysis'
})
const arg = computed(() => (route.params.arg ? String(route.params.arg) : undefined))
const shownTab = computed<Tab>(() =>
  tab.value === 'calibrate' ? 'analysis' : tab.value === 'tag' ? 'players' : tab.value,
)

const info = ref<MatchInfo | null>(null)
const missing = ref('')
const rates = ref<Record<string, Rate>>({})
let timer: number | undefined

async function load() {
  try {
    info.value = await api.match(match.value)
    missing.value = ''
  } catch (e) {
    if (!info.value) missing.value = (e as Error).message
  }
}
async function loadRates() {
  try {
    rates.value = (await api.timings(match.value)).rates || {}
  } catch {
    /* no estimate */
  }
}
onMounted(() => {
  load()
  loadRates()
})
watch(tab, load)
watch(match, () => {
  info.value = null
  load()
  loadRates()
})
onUnmounted(() => {
  clearTimeout(timer)
  document.title = 'NitoMatch'
})

const state = computed(() => (info.value ? progress(info.value) : null))
const left = computed(() => (state.value?.running && info.value?.job ? remaining(info.value.job, rates.value) : null))
// while a job runs: look again every 3 s, and say its progress in the browser tab's title
watch(state, (s, before) => {
  clearTimeout(timer)
  timer = window.setTimeout(load, s?.running ? 3000 : 10000) // something done in a tab shows here too
  if (!s?.running && before?.running) loadRates() // a job just ended: its times are in the report now
  const name = info.value?.name
  document.title =
    s?.running && name
      ? `${Math.round((s.share ?? 0) * 100)} % · ${name} · NitoMatch`
      : name
        ? `${name} · NitoMatch`
        : 'NitoMatch'
})
const to = (name: Tab) => ({ name: 'football-match', params: { id: match.value, tab: name } })
const kicker = computed(() => {
  if (!state.value) return ''
  if (state.value.running) return t('football.header.running')
  return state.value.next
    ? t('football.header.step', { n: state.value.count + 1, step: t(`football.steps.${state.value.next.id}`) })
    : t('football.header.done')
})
const jobName = computed(() => {
  const kind = info.value?.job?.kind || ''
  return ['analyse', 'names', 'answers', 'actions', 'minimap', 'cut', 'calibrate', 'motion'].includes(kind)
    ? t(`football.job.${kind}`)
    : t('football.job.other')
})
</script>

<template>
  <main class="container fb" :class="{ wide: tab === 'video' }">
    <div v-if="missing" class="error-box">{{ missing }}</div>
    <MatchHead
      :back="{ name: 'football-home' }"
      :back-label="t('football.back')"
      :kicker="kicker"
      :title="info?.name || match"
    >
      <template v-if="info" #sub>
        {{ longDate(info.date) || t('football.noDate') }} · {{ t('football.nCameras', info.cameras.length)
        }}<template v-if="info.players"> · {{ t('football.nPlayers', info.players) }}</template>
      </template>
      <!-- its room is kept when it is not shown: the title does not move when a step ends -->
      <RouterLink
        v-if="state"
        class="btn primary next"
        :class="{ hidden: state.action.tab === tab || tab === 'calibrate' || state.running }"
        :to="to(state.action.tab)"
      >
        {{ t(`football.next.${state.action.what}`) }} →
      </RouterLink>
    </MatchHead>

    <ol v-if="state" class="stepper" :aria-label="t('football.header.steps')">
      <li
        v-for="(s, k) in state.steps"
        :key="s.id"
        :class="{
          done: s.done,
          next: state.next?.id === s.id,
          here: s.tab === tab && (state.next?.id === s.id || (!state.next && s.id === 'results')),
        }"
      >
        <RouterLink :to="to(s.tab)">
          <span class="mark" aria-hidden="true">{{ s.done ? '✓' : k + 1 }}</span>
          <span
            >{{ t(`football.steps.${s.id}`) }}<small v-if="s.detail">&nbsp;{{ s.detail }}</small></span
          >
        </RouterLink>
      </li>
    </ol>

    <RouterLink v-if="state?.running && info?.job" class="running" :to="to('analysis')">
      <div class="spread">
        <b>{{ t('football.header.jobRunning', { job: jobName, pct: Math.round((state.share ?? 0) * 100) }) }}</b>
        <small>
          {{
            left
              ? t(left.sure ? 'football.analysis.left' : 'football.analysis.leftAtLeast', {
                  time: duration(left.seconds),
                })
              : t('football.analysis.measuring')
          }}
          · {{ t('football.header.canClose') }}
        </small>
      </div>
      <div class="progress thin"><div :style="{ width: `${Math.round((state.share ?? 0) * 100)}%` }"></div></div>
    </RouterLink>

    <MatchTabs
      :tabs="TABS.map((name) => ({ id: name, label: t(`football.tabs.${name}`), to: to(name) }))"
      :active="shownTab"
      :label="t('football.header.tabs')"
    />

    <component :is="VIEWS[tab]" :key="match + tab" :match="match" :arg="arg" />
  </main>
</template>

<style scoped>
.next.hidden {
  visibility: hidden;
}
.stepper {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 6px;
}
.stepper a {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border-radius: var(--radius);
  color: var(--muted);
  background: var(--panel);
  border: 1px solid var(--line);
  font-size: 13px;
  font-weight: 600;
  min-width: 0;
  height: 100%;
}
.stepper a span:last-child {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.mark {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  flex: none;
  font-size: 12px;
  background: var(--panel-2);
  border: 1px solid var(--line);
}
.stepper li.done .mark {
  background: var(--accent-2);
  color: #04121c;
  border-color: transparent;
}
.stepper li.next a {
  color: var(--text);
  border-color: var(--accent);
}
.stepper li.next .mark {
  border-color: var(--accent);
  color: var(--accent);
}
.stepper li.here a {
  box-shadow: 0 0 0 2px rgba(79, 216, 255, 0.25);
}
.running {
  display: grid;
  gap: 8px;
  padding: 10px 12px;
  border-radius: var(--radius);
  color: var(--text);
  background: rgba(79, 216, 255, 0.07);
  border: 1px solid rgba(79, 216, 255, 0.4);
}
@media (max-width: 760px) {
  .stepper {
    display: flex;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .stepper li {
    flex: none;
  }
  .stepper a {
    padding: 6px 9px;
  }
  .next {
    display: none;
  }
}
</style>
