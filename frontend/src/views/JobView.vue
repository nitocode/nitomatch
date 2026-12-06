<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import JobResults from '../components/JobResults.vue'
import { api, fmtDuration, type Hand, type Job, type JobSettings, type Stats } from '../lib/api'

const { t } = useI18n()
const route = useRoute()
const router = useRouter()
const id = route.params.id as string

const job = ref<Job | null>(null)
const stats = ref<Stats | null>(null)
const tab = ref<'video' | 'rallies' | 'stats' | 'coach' | 'replay'>('video')
const videoEl = ref<HTMLVideoElement>()
const applying = ref(false)
const loadError = ref('')
const now = ref(Date.now() / 1000)
let timer: number | undefined

const running = computed(() => job.value && ['queued', 'processing'].includes(job.value.status))
const stages = ['detect', 'shuttle', 'track', 'render'] as const
const stageIndex = computed(() => (job.value?.stage ? stages.indexOf(job.value.stage as never) : -1))
// a job that waits has no start time of its own yet (the one it shows is of its previous run)
const elapsed = computed(() =>
  job.value?.status === 'processing' && job.value.started_at ? fmtDuration(now.value - job.value.started_at) : '',
)
/** the analysis a queued job waits for */
const blocking = ref<Job | null>(null)
const cancelBusy = ref(false)
const videoVersion = computed(() => Math.round(job.value?.finished_at ?? 0))
const savedOverrides = computed(() => job.value?.settings?.rally_overrides ?? {})
const savedHanded = computed(() => job.value?.settings?.handed ?? {})
const memory = computed(() => job.value?.error_memory ?? null)

async function poll() {
  now.value = Date.now() / 1000
  try {
    const j = await api.job(id)
    const finishedNow = job.value && job.value.status !== 'done' && j.status === 'done'
    job.value = j
    if (j.status === 'done' && (!stats.value || finishedNow)) stats.value = await api.stats(id)
    blocking.value =
      j.status === 'queued' ? ((await api.jobs()).find((o) => o.status === 'processing' && o.id !== id) ?? null) : null
    if (!['queued', 'processing'].includes(j.status)) {
      clearInterval(timer)
      timer = undefined
    }
  } catch (e) {
    loadError.value = (e as Error).message
  }
}

onMounted(async () => {
  await poll()
  if (running.value) timer = window.setInterval(poll, 1000)
})
onUnmounted(() => clearInterval(timer))

async function seek(time: number) {
  await nextTick()
  const v = videoEl.value
  if (!v) return
  v.currentTime = Math.max(0, time - 0.5)
  v.play().catch(() => {})
}

async function launch(settings: JobSettings) {
  applying.value = true
  try {
    job.value = await api.start(id, settings)
    stats.value = null
    clearInterval(timer)
    timer = window.setInterval(poll, 1000)
  } catch (e) {
    alert((e as Error).message)
  } finally {
    applying.value = false
  }
}

function applyCorrections(overrides: Record<string, -1 | 0 | 1>, handed: Record<string, Hand>) {
  if (job.value?.settings) launch({ ...job.value.settings, rally_overrides: overrides, handed })
}

// ------------------------------------------------------------- cancel
async function cancel() {
  if (!job.value) return
  // a job that already has a result gets it back: the new run has not touched it
  if (!confirm(t(job.value.result_settings ? 'job.confirmCancelKeep' : 'job.confirmCancel'))) return
  cancelBusy.value = true
  try {
    job.value = await api.cancel(id)
    await poll()
  } catch (e) {
    alert((e as Error).message)
  } finally {
    cancelBusy.value = false
  }
}

async function cancelBlocking() {
  const other = blocking.value
  if (!other || !confirm(t('job.confirmCancelOther', { name: other.filename }))) return
  await api.cancel(other.id).catch((e) => alert(e.message))
  await poll()
}

/** the cancelled run again, with the settings it had */
function restart() {
  const settings = job.value?.cancelled_settings ?? job.value?.settings
  if (settings) launch(settings)
}

async function remove() {
  if (!confirm(t('home.confirmDelete'))) return
  try {
    await api.remove(id)
    router.push({ name: 'home' })
  } catch (e) {
    alert((e as Error).message)
  }
}

// "the last analysis was cancelled" is said above the previous result until read (kept per browser)
const SEEN_KEY = `nitobad:cancel-seen:${id}`
const seen = ref(Number(localStorage.getItem(SEEN_KEY) ?? 0))
const keptResult = computed(
  () => job.value?.status === 'done' && !!job.value.cancelled_settings && (job.value.cancelled_at ?? 0) > seen.value,
)
function dismiss() {
  seen.value = job.value?.cancelled_at ?? 0
  localStorage.setItem(SEEN_KEY, String(seen.value))
}

const loadReplay = (t0: number, t1: number) => api.replay(id, t0, t1)

// ------------------------------------------------------------- 10 s jumps (buttons, J / K)
const SKIP_S = 10
function skip(seconds: number) {
  const v = videoEl.value
  if (!v) return
  const end = Number.isFinite(v.duration) ? v.duration : Infinity
  v.currentTime = Math.min(Math.max(0, v.currentTime + seconds), Math.max(0, end - 0.05))
}
function onKey(e: KeyboardEvent) {
  if (tab.value !== 'video' || e.ctrlKey || e.metaKey || e.altKey) return
  const el = e.target as HTMLElement | null
  // typing somewhere: the letters belong to the field
  if (el && (el.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName))) return
  const k = e.key.toLowerCase()
  if (k !== 'j' && k !== 'k') return
  e.preventDefault()
  skip(k === 'j' ? -SKIP_S : SKIP_S)
}
onMounted(() => window.addEventListener('keydown', onKey))
onUnmounted(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <main class="container">
    <div v-if="loadError" class="error-box">{{ loadError }}</div>
    <template v-else-if="job">
      <div class="head">
        <RouterLink :to="{ name: 'home' }" class="btn ghost sm">← {{ t('job.back') }}</RouterLink>
        <div class="title-wrap">
          <div class="kicker">{{ t(`status.${job.cancelling ? 'cancelling' : job.status}`) }}</div>
          <h1 class="title" :title="job.filename">{{ job.filename }}</h1>
        </div>
        <RouterLink v-if="!running" :to="{ name: 'setup', params: { id } }" class="btn sm">{{
          t('job.settings')
        }}</RouterLink>
      </div>

      <!-- progress -->
      <section v-if="running" class="panel hud progress-panel">
        <div class="row between">
          <h3>{{ t('job.progress') }}</h3>
          <span class="muted small">{{ elapsed && t('job.elapsed', { t: elapsed }) }}</span>
        </div>
        <div class="big-pct">{{ Math.round(job.progress * 100) }}<span>%</span></div>
        <div class="progress"><div :style="{ width: `${job.progress * 100}%` }" /></div>
        <ol class="stages">
          <li v-for="(s, i) in stages" :key="s" :class="{ on: i === stageIndex, done: i < stageIndex }">
            {{ t(`stage.${s}`) }}
          </li>
        </ol>
        <p v-if="blocking" class="waiting small">
          <span class="muted">{{
            t('job.waiting', { name: blocking.filename, pct: Math.round(blocking.progress * 100) })
          }}</span>
          <button class="btn sm ghost danger" :disabled="blocking.cancelling" @click="cancelBlocking">
            {{ blocking.cancelling ? t('status.cancelling') : t('job.cancelOther') }}
          </button>
        </p>
        <div class="row">
          <button class="btn danger cancel" :disabled="cancelBusy || job.cancelling" @click="cancel">
            {{ job.cancelling ? t('status.cancelling') : t('job.cancel') }}
          </button>
        </div>
      </section>

      <section v-else-if="job.status === 'cancelled'" class="panel cancelled">
        <h3>{{ t('job.cancelled') }}</h3>
        <p class="muted">{{ t('job.cancelledText') }}</p>
        <div class="row">
          <button class="btn primary" :disabled="applying" @click="restart">{{ t('job.restart') }}</button>
          <button class="btn ghost danger" @click="remove">{{ t('home.delete') }}</button>
        </div>
      </section>

      <section v-else-if="job.status === 'error'" class="panel">
        <h3>{{ t('job.failed') }}</h3>
        <template v-if="memory">
          <p v-if="memory.system">
            {{ t('job.memory.system') }}
            <template v-if="memory.disk_low">{{
              t('job.memory.disk', { gb: memory.disk_free_gb, drive: memory.drive })
            }}</template>
          </p>
          <p v-else>{{ t('job.memory.gpu') }}</p>
          <p class="fix">
            {{ memory.system ? t('job.memory.systemFix', { drive: memory.drive }) : t('job.memory.gpuFix') }}
          </p>
          <details>
            <summary class="small muted">{{ t('job.memory.details') }}</summary>
            <pre class="error-box err">{{ job.error }}</pre>
          </details>
        </template>
        <pre v-else class="error-box err">{{ job.error }}</pre>
        <RouterLink :to="{ name: 'setup', params: { id } }" class="btn primary">{{ t('job.retry') }}</RouterLink>
      </section>

      <!-- results -->
      <div v-if="keptResult" class="panel kept">
        <span>{{ t('job.keptResult') }}</span>
        <button class="btn sm" :disabled="applying" @click="restart">{{ t('job.restartCancelled') }}</button>
        <button class="btn sm ghost" @click="dismiss">{{ t('job.dismiss') }}</button>
      </div>
      <JobResults
        v-if="job.status === 'done' && stats"
        v-model:tab="tab"
        :stats="stats"
        editable
        :saved-overrides="savedOverrides"
        :saved-handed="savedHanded"
        :applying="applying"
        :load-replay="loadReplay"
        @seek="seek"
        @apply="applyCorrections"
      >
        <template #video>
          <video
            ref="videoEl"
            :src="api.videoUrl(id, videoVersion)"
            controls
            playsinline
            preload="metadata"
            class="video"
          />
          <div class="row between">
            <div class="skip" role="group" :aria-label="t('job.skip.group')">
              <button
                class="btn sm"
                :title="t('job.skip.back')"
                :aria-label="t('job.skip.back')"
                @click="skip(-SKIP_S)"
              >
                <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">
                  <path
                    d="M11 6 5 12l6 6M18 6l-6 6 6 6"
                    fill="none"
                    stroke="currentColor"
                    stroke-width="2.4"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                  />
                </svg>
                10 s <kbd>J</kbd>
              </button>
              <button
                class="btn sm"
                :title="t('job.skip.forward')"
                :aria-label="t('job.skip.forward')"
                @click="skip(SKIP_S)"
              >
                10 s
                <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">
                  <path
                    d="m6 6 6 6-6 6M13 6l6 6-6 6"
                    fill="none"
                    stroke="currentColor"
                    stroke-width="2.4"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                  />
                </svg>
                <kbd>K</kbd>
              </button>
            </div>
            <span class="small muted hint">{{ t('job.rerenderHint') }}</span>
            <a class="btn primary" :href="api.downloadUrl(id)">{{ t('job.download') }}</a>
          </div>
        </template>
      </JobResults>
    </template>
  </main>
</template>

<style scoped>
.skip {
  display: inline-flex;
  gap: 6px;
}
.hint {
  flex: 1;
  min-width: 200px;
}
.fix {
  font-weight: 600;
}
.waiting {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin: 0;
}
/* same width whether it says "cancel" or "cancelling": nothing moves under the cursor */
.cancel {
  min-width: 190px;
}
.cancelled {
  max-width: 720px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.cancelled p {
  margin: 0;
}
.kept {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 14px;
  padding: 10px 14px;
}
.kept span {
  flex: 1;
  min-width: 220px;
}
.head {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 18px;
}
.title-wrap {
  min-width: 0;
  flex: 1;
}
.title {
  font-size: 22px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.row.between {
  justify-content: space-between;
}
.progress-panel {
  max-width: 720px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.big-pct {
  font-size: 56px;
  font-weight: 700;
  line-height: 1;
  color: var(--accent);
}
.big-pct span {
  font-size: 24px;
  margin-left: 4px;
}
.stages {
  list-style: none;
  padding: 0;
  margin: 0;
  display: grid;
  gap: 6px;
}
.stages li {
  color: var(--dim);
  padding-left: 22px;
  position: relative;
}
.stages li::before {
  content: '';
  position: absolute;
  left: 4px;
  top: 7px;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  border: 2px solid currentColor;
}
.stages li.on {
  color: var(--accent);
  font-weight: 600;
}
.stages li.done {
  color: var(--accent-2);
}
.stages li.done::before {
  background: currentColor;
}
.err {
  white-space: pre-wrap;
  font-family: inherit;
}
.video {
  width: 100%;
  max-height: 76vh;
  background: #000;
  border-radius: var(--radius);
}
</style>
