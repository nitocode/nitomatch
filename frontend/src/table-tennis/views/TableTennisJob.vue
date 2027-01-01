<script setup lang="ts">
// A table tennis analysis: its progress while it runs, then its results in tabs (the match, the statistics, the
// placement of the balls, the advice, the 3D replay, the video and its files). A correction (a point's winner, a rally
// that is not a point, the names, the score) is computed again on the server in about a second; the video with its
// overlay is drawn again on demand.
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import RoomError from '../../components/RoomError.vue'
import '../table-tennis.css'
import { api, type Job, type Match, type Settings } from '../lib/api'
import type { HudOptions } from '../lib/hud'
import { timeLeft } from '../../lib/left'
import CoachTab from './CoachTab.vue'
import ExportTab from './ExportTab.vue'
import MatchTab from './MatchTab.vue'
import FootworkTab from './FootworkTab.vue'
import PlacementTab from './PlacementTab.vue'
import ReplayTab from './ReplayTab.vue'
import StatsTab from './StatsTab.vue'

const { t } = useI18n()
const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const job = ref<Job | null>(null)
const match = ref<Match | null>(null)
const error = ref('')
const TABS = ['match', 'stats', 'placement', 'footwork', 'coach', 'replay', 'export'] as const
type Tab = (typeof TABS)[number]
const tab = computed<Tab>(() => (TABS.includes(route.params.tab as Tab) ? (route.params.tab as Tab) : 'match'))
let timer: number | undefined
let loadedAt = 0

async function refresh() {
  try {
    const j = await api.job(id.value)
    job.value = j
    error.value = ''
    const stamp = j.finished_at || 0
    if (j.status === 'done' && (stamp !== loadedAt || !match.value)) {
      match.value = await api.match(id.value)
      loadedAt = stamp
    }
  } catch (e) {
    error.value = (e as Error).message
  }
  clearTimeout(timer)
  if (running.value) timer = window.setTimeout(refresh, 1200)
}
const running = computed(() => job.value?.status === 'queued' || job.value?.status === 'processing')

/** a correction: the results computed again from what was read, then shown */
async function correct(changes: Partial<Settings>) {
  try {
    job.value = await api.correct(id.value, changes)
    refresh()
  } catch (e) {
    alert((e as Error).message)
  }
}
async function redraw(hud: HudOptions) {
  try {
    job.value = await api.redraw(id.value, hud)
    refresh()
  } catch (e) {
    alert((e as Error).message)
  }
}
async function condensed() {
  try {
    job.value = await api.makeCondensed(id.value)
    refresh()
  } catch (e) {
    alert((e as Error).message)
  }
}
async function cancel() {
  job.value = await api.cancel(id.value).catch(() => job.value)
  refresh()
}
onMounted(refresh)
onUnmounted(() => clearTimeout(timer))
watch(id, () => {
  match.value = null
  loadedAt = 0
  refresh()
})

const go = (k: Tab) => router.push({ name: 'table-tennis-job', params: { id: id.value, tab: k } })
/** a moment to open the video at, and a point to open the replay on: picked in another tab */
const at = ref<number | null>(null)
const point = ref(0)
function watchAt(t: number) {
  at.value = t
  go('match')
}
function replay(i: number) {
  point.value = i
  go('replay')
}
watch(tab, (k) => {
  if (k !== 'match') at.value = null
})

const names = computed(() => match.value?.names || ['A', 'B'])
const version = computed(() => Math.round(job.value?.finished_at || 0))
const video = computed(() =>
  job.value?.has_output ? api.videoUrl(id.value, version.value) : api.analysedUrl(id.value),
)
const note = computed(() =>
  !job.value?.has_output ? t('tt.points.noHud') : job.value.video_stale ? t('tt.points.stale') : undefined,
)
const tracks = (t0: number, t1: number, every: number) => api.tracks(id.value, Math.max(0, t0), t1, every)
</script>

<template>
  <main class="container tt wide">
    <div class="spread">
      <RouterLink :to="{ name: 'table-tennis-home' }" class="muted small">← {{ t('tt.back') }}</RouterLink>
      <RouterLink :to="{ name: 'table-tennis-setup', params: { id } }" class="muted small">{{
        t('tt.job.setup')
      }}</RouterLink>
    </div>
    <p v-if="error" class="error-box">{{ error }}</p>
    <template v-if="job">
      <header class="spread">
        <div class="stack tight">
          <h1>{{ job.filename }}</h1>
          <small v-if="match">
            {{ names[0] }} – {{ names[1] }} · {{ match.score.text }} ·
            {{ t('tt.job.points', { n: match.points.length }, match.points.length) }}
          </small>
        </div>
        <span class="badge" :class="job.status">{{ t(`tt.status.${job.status}`) }}</span>
      </header>

      <section v-if="running && !match" class="panel">
        <div class="spread">
          <b>{{ t(`tt.stage.${job.stage || 'queued'}`) }}</b>
          <span class="mono">{{ Math.round((job.progress || 0) * 100) }} %</span>
        </div>
        <div class="bar"><i :style="{ width: `${Math.round((job.progress || 0) * 100)}%` }"></i></div>
        <b v-if="timeLeft(job.left, t)" class="mono" role="status">{{ timeLeft(job.left, t) }}</b>
        <small>{{ t('tt.job.wait') }}</small>
        <div class="row">
          <button class="btn sm ghost danger" :disabled="job.cancelling" @click="cancel">
            {{ t('tt.job.cancel') }}
          </button>
        </div>
      </section>
      <section v-else-if="job.status === 'error'" class="panel">
        <RoomError v-if="job.error_room" :room="job.error_room" style="margin-bottom: 12px" />
        <p v-else class="error-box">{{ job.error }}</p>
        <button class="btn" @click="router.push({ name: 'table-tennis-setup', params: { id } })">
          {{ t('tt.job.retry') }}
        </button>
      </section>
      <section v-else-if="job.status === 'uploaded' || (job.status === 'cancelled' && !match)" class="panel">
        <p>{{ t('tt.job.notStarted') }}</p>
        <button class="btn primary" @click="router.push({ name: 'table-tennis-setup', params: { id } })">
          {{ t('tt.job.toSetup') }}
        </button>
      </section>

      <template v-if="match">
        <p v-if="running && !(job.only_condensed && tab === 'export')" class="notice" role="status">
          {{ job.only_condensed ? t('tt.condensed.making') : t('tt.job.updating') }} {{ timeLeft(job.left, t) }}
        </p>
        <p v-if="job.correct_error" class="error-box">{{ job.correct_error }}</p>
        <nav class="tabs" role="tablist">
          <RouterLink
            v-for="k in TABS"
            :key="k"
            role="tab"
            :aria-selected="tab === k"
            class="btn sm"
            :class="{ active: tab === k }"
            :to="{ name: 'table-tennis-job', params: { id, tab: k } }"
            >{{ t(`tt.tabs.${k}`) }}</RouterLink
          >
        </nav>
        <MatchTab
          v-if="tab === 'match'"
          :video="video"
          :match="match"
          :editable="!running"
          :note="note"
          :at="at"
          @correct="correct"
          @replay="replay"
        />
        <StatsTab v-else-if="tab === 'stats'" :match="match" @watch="watchAt" />
        <PlacementTab v-else-if="tab === 'placement'" :match="match" @watch="watchAt" />
        <FootworkTab v-else-if="tab === 'footwork'" :match="match" @watch="watchAt" />
        <CoachTab v-else-if="tab === 'coach'" :match="match" :editable="!running" @correct="correct" />
        <ReplayTab v-else-if="tab === 'replay'" :match="match" :point="point" :tracks="tracks" />
        <ExportTab
          v-else
          :id="id"
          :job="job"
          :match="match"
          :busy="running"
          @correct="correct"
          @redraw="redraw"
          @condensed="condensed"
          @cancel="cancel"
        />
      </template>
    </template>
    <p v-else-if="!error" class="muted">{{ t('tt.loading') }}</p>
  </main>
</template>

<style scoped>
.tabs {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.bar {
  height: 8px;
  background: var(--bg-2);
  border-radius: 4px;
  overflow: hidden;
}
.bar i {
  display: block;
  height: 100%;
  background: var(--accent);
  transition: width 0.4s;
}
.mono {
  font-variant-numeric: tabular-nums;
}
</style>
