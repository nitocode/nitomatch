<script setup lang="ts">
// A goalkeeper session: its name, where it stands, a running analysis with its progress whatever the tab, then
// the tabs: the analysis, the goal marked on the views (optional), the video where the actions are checked, the
// results. Looks again every few seconds while something runs.
import { timeLeft } from '../../lib/left'
import { computed, onMounted, onUnmounted, provide, ref, watch, type Component } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import MatchHead from '../../components/match/MatchHead.vue'
import MatchTabs from '../../components/match/MatchTabs.vue'
import { longDate } from '../../football/lib/format'
import '../../football/football.css'
import { api, isRunning, share, type SessionInfo } from '../lib/api'
import AnalysisTab from './AnalysisTab.vue'
import GoalTab from './GoalTab.vue'
import ResultsTab from './ResultsTab.vue'
import VideoTab from './VideoTab.vue'

type Tab = 'analysis' | 'goal' | 'video' | 'results'
const { t } = useI18n()
const route = useRoute()
const session = computed(() => String(route.params.id))
const TABS: Tab[] = ['analysis', 'goal', 'video', 'results']
const VIEWS: Record<Tab, Component> = { analysis: AnalysisTab, goal: GoalTab, video: VideoTab, results: ResultsTab }
const tab = computed<Tab>(() => {
  const asked = String(route.params.tab || 'analysis') as Tab
  return asked in VIEWS ? asked : 'analysis'
})
const arg = computed(() => (route.params.arg ? String(route.params.arg) : undefined))

const info = ref<SessionInfo | null>(null)
const missing = ref('')
let timer: number | undefined

async function load() {
  try {
    info.value = await api.session(session.value)
    missing.value = ''
  } catch (e) {
    if (!info.value) missing.value = (e as Error).message
  }
  clearTimeout(timer)
  timer = window.setTimeout(load, isRunning(info.value?.job) ? 2000 : 12000)
}
// the tabs tell when they changed the session (a goal marked, an analysis started), and get it from here
provide('reload', load)
onMounted(load)
watch(session, () => {
  info.value = null
  load()
})
onUnmounted(() => {
  clearTimeout(timer)
  document.title = 'NitoMatch'
})

const running = computed(() => isRunning(info.value?.job))
const done = computed(() => share(info.value?.job))
const marked = computed(() => (info.value?.views || []).filter((v) => v.marked).length)
watch([running, done, info], () => {
  const name = info.value?.name
  document.title =
    running.value && name
      ? `${Math.round(done.value * 100)} % · ${name} · NitoMatch`
      : name
        ? `${name} · NitoMatch`
        : 'NitoMatch'
})
const to = (name: Tab) => ({ name: 'goalkeeper-session', params: { id: session.value, tab: name } })
const kicker = computed(() => {
  if (!info.value) return ''
  if (running.value) return t('goalkeeper.header.running')
  return t(`goalkeeper.header.${info.value.status}`)
})
/** what to do next, and the tab where it is done */
const next = computed<{ tab: Tab; what: string } | null>(() => {
  if (!info.value || running.value) return null
  if (info.value.status !== 'analysed') return { tab: 'analysis', what: 'analyse' }
  return tab.value === 'video' ? { tab: 'results', what: 'results' } : { tab: 'video', what: 'check' }
})
</script>

<template>
  <main class="container fb" :class="{ wide: tab === 'video' }">
    <div v-if="missing" class="error-box">{{ missing }}</div>
    <MatchHead
      :back="{ name: 'goalkeeper-home' }"
      :back-label="t('goalkeeper.back')"
      :kicker="kicker"
      :title="info?.name || session"
    >
      <template v-if="info" #sub>
        {{ longDate(info.date) || t('football.noDate') }}
        <template v-if="info.goalkeeper?.name"> · {{ info.goalkeeper.name }}</template>
        <template v-if="info.goal"> · {{ t(`goalkeeper.goals.${info.goal.format}.name`) }}</template>
      </template>
      <RouterLink v-if="next" class="btn primary next" :class="{ hidden: next.tab === tab }" :to="to(next.tab)">
        {{ t(`goalkeeper.next.${next.what}`) }} →
      </RouterLink>
    </MatchHead>

    <RouterLink v-if="running && info?.job" class="running" :to="to('analysis')">
      <div class="spread">
        <b>{{ t('goalkeeper.header.jobRunning', { pct: Math.round(done * 100) }) }}</b>
        <small>{{ timeLeft(info.job.left, t) }} {{ t('football.header.canClose') }}</small>
      </div>
      <div class="progress thin"><div :style="{ width: `${Math.round(done * 100)}%` }"></div></div>
    </RouterLink>

    <MatchTabs
      :tabs="
        TABS.map((name) => ({
          id: name,
          label: t(`goalkeeper.tabs.${name}`),
          to: to(name),
          count: name === 'goal' ? marked : null,
        }))
      "
      :active="tab"
      :label="t('football.header.tabs')"
    />

    <component :is="VIEWS[tab]" v-if="info" :key="session + tab" :session="session" :info="info" :arg="arg" />
    <p v-else-if="!missing" class="muted">{{ t('football.loading') }}</p>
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
