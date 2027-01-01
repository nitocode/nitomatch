<script setup lang="ts">
// The table tennis home: send a video, the analyses (each with where it stands and its score), how to film.
import { onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import SportIcon from '../../components/SportIcon.vue'
import '../table-tennis.css'
import { api, clock, type Job } from '../lib/api'
import { timeLeft } from '../../lib/left'
import SportSwitch from '../../components/SportSwitch.vue'

const { t } = useI18n()
const router = useRouter()
const jobs = ref<Job[] | null>(null)
const error = ref('')
const sendError = ref('') // kept apart: a refresh of the list does not clear it
const sending = ref<number | null>(null)
const input = ref<HTMLInputElement | null>(null)
let timer: number | undefined

async function refresh() {
  try {
    jobs.value = await api.jobs()
    error.value = ''
  } catch (e) {
    error.value = (e as Error).message
  }
  clearTimeout(timer)
  const busy = (jobs.value || []).some((j) => j.status === 'queued' || j.status === 'processing')
  timer = window.setTimeout(refresh, busy ? 2000 : 15000)
}

async function send(ev: Event) {
  const file = (ev.target as HTMLInputElement).files?.[0]
  if (!file) return
  sending.value = 0
  sendError.value = ''
  try {
    const job = await api.upload(file, (f) => (sending.value = f))
    router.push({ name: 'table-tennis-setup', params: { id: job.id } })
  } catch (e) {
    sendError.value = (e as Error).message
  } finally {
    sending.value = null
    if (input.value) input.value.value = ''
  }
}

async function remove(job: Job) {
  if (!confirm(t('tt.home.confirmDelete', { name: job.filename }))) return
  await api.remove(job.id).catch((e) => alert((e as Error).message))
  refresh()
}

function open(job: Job) {
  router.push(
    job.status === 'uploaded' || (job.status === 'cancelled' && !job.has_output) || job.status === 'error'
      ? { name: 'table-tennis-setup', params: { id: job.id } }
      : { name: 'table-tennis-job', params: { id: job.id } },
  )
}

onMounted(refresh)
onUnmounted(() => clearTimeout(timer))
const FILM = ['high', 'place', 'whole', 'board', 'fixed', 'fps']
</script>

<template>
  <main class="container tt">
    <SportSwitch :current="'table_tennis'" />
    <section class="hero">
      <div class="kicker">{{ t('tt.home.kicker') }}</div>
      <h1>{{ t('tt.home.title') }}</h1>
      <p class="muted lead">{{ t('tt.home.subtitle') }}</p>
    </section>

    <section class="panel hud start">
      <SportIcon id="table_tennis" :size="44" class="icon" />
      <div class="start-title">{{ t('tt.home.start') }}</div>
      <div class="muted small">{{ t('tt.home.startHelp') }}</div>
      <div class="row actions">
        <label class="btn primary" :class="{ disabled: sending !== null }">
          {{ sending === null ? t('tt.home.send') : t('tt.home.sending', { p: Math.round(sending * 100) }) }}
          <input
            ref="input"
            type="file"
            accept="video/*,.mp4,.mov,.m4v,.mkv,.avi,.webm"
            hidden
            :disabled="sending !== null"
            @change="send"
          />
        </label>
      </div>
    </section>

    <section class="recent">
      <h2>{{ t('tt.home.analyses') }}</h2>
      <p v-if="sendError" class="error-box">{{ sendError }}</p>
      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-else-if="!jobs" class="muted">{{ t('tt.loading') }}</p>
      <div v-else-if="!jobs.length" class="panel empty">
        <b>{{ t('tt.home.empty') }}</b>
        <small>{{ t('tt.home.emptyHelp') }}</small>
        <ul>
          <li v-for="k in FILM" :key="k">{{ t(`tt.film.${k}`) }}</li>
        </ul>
      </div>
      <div v-else class="cards">
        <article
          v-for="j in jobs"
          :key="j.id"
          class="panel job"
          role="link"
          tabindex="0"
          @click="open(j)"
          @keydown.enter="open(j)"
        >
          <img :src="api.thumbUrl(j.id)" alt="" class="thumb" loading="lazy" />
          <header>
            <div class="stack tight">
              <h3 class="name">{{ j.filename }}</h3>
              <small>{{ clock(j.meta?.duration_s || 0) }}</small>
            </div>
            <span class="badge" :class="j.status">{{ t(`tt.status.${j.status}`) }}</span>
          </header>
          <div v-if="j.status === 'processing' || j.status === 'queued'" class="bar">
            <i :style="{ width: `${Math.round((j.progress || 0) * 100)}%` }"></i>
          </div>
          <small v-if="timeLeft(j.left, t)">{{ timeLeft(j.left, t) }}</small>
          <div class="spread">
            <span class="go">{{ t(j.status === 'done' ? 'tt.home.goResults' : 'tt.home.goSetup') }} →</span>
            <button class="btn sm ghost danger" :disabled="j.status === 'processing'" @click.stop="remove(j)">
              {{ t('tt.delete') }}
            </button>
          </div>
        </article>
      </div>
    </section>

    <section class="panel">
      <h2>{{ t('tt.home.filmTitle') }}</h2>
      <ul class="muted">
        <li v-for="k in FILM" :key="k">{{ t(`tt.film.${k}`) }}</li>
      </ul>
    </section>
  </main>
</template>

<style scoped>
.start {
  justify-items: center;
  text-align: center;
  padding: 28px 16px;
}
.start-title {
  font-size: 18px;
  font-weight: 700;
}
.btn.disabled {
  opacity: 0.6;
  pointer-events: none;
}
.job {
  cursor: pointer;
}
.job:hover {
  border-color: var(--accent);
}
.thumb {
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: cover;
  border-radius: var(--radius);
  background: var(--bg-2);
}
.name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.bar {
  height: 6px;
  background: var(--bg-2);
  border-radius: 3px;
  overflow: hidden;
}
.bar i {
  display: block;
  height: 100%;
  background: var(--accent);
  transition: width 0.4s;
}
.empty ul,
.panel ul {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 4px;
}
</style>
