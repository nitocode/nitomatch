<script setup lang="ts">
// A tennis analysis: its progress while it runs, then its results in tabs (points and video, statistics,
// advice, shots, replay, video and export). A correction (a point's winner, a point that is not one, the names, the
// score) is computed again on the server in about a second; the HUD video is drawn again on demand.
import { timeLeft } from '../../lib/left'
import RoomError from '../../components/RoomError.vue'
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import '../tennis.css'
import { racketApi, type Job, type Match, type Settings } from '../lib/api'
import CoachTab from './CoachTab.vue'
import ExportTab from './ExportTab.vue'
import PointsTab from './PointsTab.vue'
import Replay3DTab from './Replay3DTab.vue'
import ReplayTab from './ReplayTab.vue'
import ShotsTab from './ShotsTab.vue'
import StatsTab from './StatsTab.vue'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const api = racketApi(padel)

const { t } = useI18n()
const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const job = ref<Job | null>(null)
const match = ref<Match | null>(null)
const error = ref('')
const ALL_TABS = ['points', 'stats', 'coach', 'shots', 'replay3d', 'replay', 'export'] as const
type Tab = (typeof ALL_TABS)[number]
// the 3D replay draws tennis's court and racket
const TABS: readonly Tab[] = ALL_TABS.filter((k) => !padel || k !== 'replay3d')
const tab = computed<Tab>(() => (TABS.includes(route.params.tab as Tab) ? (route.params.tab as Tab) : 'points'))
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
  const running = job.value && (job.value.status === 'queued' || job.value.status === 'processing')
  if (running) timer = window.setTimeout(refresh, 1200)
}

/** a correction: the results computed again from the caches, then shown */
async function correct(changes: Partial<Settings>) {
  try {
    job.value = await api.correct(id.value, changes)
    refresh()
  } catch (e) {
    alert((e as Error).message)
  }
}
async function redraw() {
  try {
    job.value = await api.redraw(id.value)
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

const running = computed(() => job.value?.status === 'queued' || job.value?.status === 'processing')
const names = computed(() => match.value?.names || ['A', 'B'])
const videoVersion = computed(() => Math.round(job.value?.finished_at || 0))
</script>

<template>
  <main class="container tn wide">
    <div class="spread">
      <RouterLink :to="{ name: padel ? 'padel-home' : 'tennis-home' }" class="muted small"
        >← {{ t('tennis.back') }}</RouterLink
      >
      <RouterLink :to="{ name: padel ? 'padel-setup' : 'tennis-setup', params: { id } }" class="muted small">{{
        t('tennis.job.setup')
      }}</RouterLink>
    </div>
    <p v-if="error" class="error-box">{{ error }}</p>
    <template v-if="job">
      <header class="spread">
        <div class="stack tight">
          <h1>{{ job.filename }}</h1>
          <small v-if="match">
            {{ names[0] }} – {{ names[1] }} · {{ match.score.text }} · {{ t('tennis.job.points', match.points.length) }}
          </small>
        </div>
        <span class="badge" :class="job.status">{{ t(`tennis.status.${job.status}`) }}</span>
      </header>

      <section v-if="running && !match" class="panel">
        <div class="spread">
          <b>{{ t(`tennis.stage.${job.stage || 'queued'}`) }}</b>
          <span class="mono">{{ Math.round((job.progress || 0) * 100) }} %</span>
        </div>
        <div class="bar"><i :style="{ width: `${Math.round((job.progress || 0) * 100)}%` }"></i></div>
        <b v-if="timeLeft(job.left, t)" class="mono" role="status">{{ timeLeft(job.left, t) }}</b>
        <small>{{ t('tennis.job.wait') }}</small>
        <div class="row">
          <button class="btn sm ghost danger" :disabled="job.cancelling" @click="cancel">
            {{ t('tennis.job.cancel') }}
          </button>
        </div>
      </section>
      <section v-else-if="job.status === 'error'" class="panel">
        <RoomError v-if="job.error_room" :room="job.error_room" style="margin-bottom: 12px" />
        <p v-else class="error-box">{{ job.error }}</p>
        <button class="btn" @click="router.push({ name: padel ? 'padel-setup' : 'tennis-setup', params: { id } })">
          {{ t('tennis.job.retry') }}
        </button>
      </section>
      <section v-else-if="job.status === 'uploaded' || (job.status === 'cancelled' && !match)" class="panel">
        <p>{{ t('tennis.job.notStarted') }}</p>
        <button
          class="btn primary"
          @click="router.push({ name: padel ? 'padel-setup' : 'tennis-setup', params: { id } })"
        >
          {{ t('tennis.job.toSetup') }}
        </button>
      </section>

      <template v-if="match">
        <p v-if="running" class="notice">{{ t('tennis.job.updating') }} {{ timeLeft(job.left, t) }}</p>
        <p v-if="job.correct_error" class="error-box">{{ job.correct_error }}</p>
        <nav class="tabs" role="tablist">
          <RouterLink
            v-for="k in TABS"
            :key="k"
            role="tab"
            class="btn sm"
            :class="{ active: tab === k }"
            :to="{ name: padel ? 'padel-job' : 'tennis-job', params: { id, tab: k } }"
            >{{ t(`tennis.tabs.${k}`) }}</RouterLink
          >
        </nav>
        <PointsTab
          v-if="tab === 'points'"
          :id="id"
          :job="job"
          :match="match"
          :version="videoVersion"
          @correct="correct"
        />
        <StatsTab v-else-if="tab === 'stats'" :match="match" />
        <CoachTab v-else-if="tab === 'coach'" :match="match" @correct="correct" />
        <ShotsTab v-else-if="tab === 'shots'" :match="match" :settings="job.settings" @correct="correct" />
        <Replay3DTab v-else-if="tab === 'replay3d'" :id="id" :match="match" />
        <ReplayTab v-else-if="tab === 'replay'" :id="id" :match="match" />
        <ExportTab
          v-else
          :id="id"
          :job="job"
          :match="match"
          :version="videoVersion"
          @correct="correct"
          @redraw="redraw"
        />
      </template>
    </template>
    <p v-else-if="!error" class="muted">{{ t('tennis.loading') }}</p>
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
