<script setup lang="ts">
// The tennis home: send a video, the analyses (each with where it stands and its score), how to film.
import { timeLeft } from '../../lib/left'
import { onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import SportIcon from '../../components/SportIcon.vue'
import '../tennis.css'
import { racketApi, clock, type Job } from '../lib/api'
import SportSwitch from '../../components/SportSwitch.vue'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const api = racketApi(padel)

const { t, locale } = useI18n()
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
    router.push({ name: padel ? 'padel-setup' : 'tennis-setup', params: { id: job.id } })
  } catch (e) {
    sendError.value = (e as Error).message
  } finally {
    sending.value = null
    if (input.value) input.value.value = ''
  }
}

async function remove(job: Job) {
  if (!confirm(t('tennis.home.confirmDelete', { name: job.filename }))) return
  await api.remove(job.id).catch((e) => alert((e as Error).message))
  refresh()
}

function open(job: Job) {
  router.push(
    job.status === 'uploaded' || (job.status === 'cancelled' && !job.has_output) || job.status === 'error'
      ? { name: padel ? 'padel-setup' : 'tennis-setup', params: { id: job.id } }
      : { name: padel ? 'padel-job' : 'tennis-job', params: { id: job.id } },
  )
}

onMounted(refresh)
onUnmounted(() => clearTimeout(timer))
const FILM = ['high', 'behind', 'whole', 'fixed', 'fps']
</script>

<template>
  <main class="container tn">
    <SportSwitch :current="padel ? 'padel' : 'tennis'" />
    <section class="hero">
      <div class="kicker">{{ padel ? 'Padel · 2 × 2' : t('tennis.home.kicker') }}</div>
      <h1>
        {{ padel ? (locale === 'fr' ? 'Analyse de match de padel' : 'Padel match analysis') : t('tennis.home.title') }}
      </h1>
      <p class="muted lead">
        {{
          padel
            ? locale === 'fr'
              ? 'Retrouve tes échanges, revois les frappes et personnalise le score sur ta vidéo. Analyse bêta, à vérifier après les vitres et les changements de plan.'
              : 'Review rallies and shots and design your scoreboard. Beta analysis, check wall rebounds and camera cuts.'
            : t('tennis.home.subtitle')
        }}
      </p>
    </section>

    <section class="panel hud start">
      <SportIcon :id="padel ? 'padel' : 'tennis'" :size="44" class="icon" />
      <div class="start-title">{{ t('tennis.home.start') }}</div>
      <div class="muted small">{{ t('tennis.home.startHelp') }}</div>
      <div class="row actions">
        <label class="btn primary" :class="{ disabled: sending !== null }">
          {{ sending === null ? t('tennis.home.send') : t('tennis.home.sending', { p: Math.round(sending * 100) }) }}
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
      <h2>{{ t('tennis.home.analyses') }}</h2>
      <p v-if="sendError" class="error-box">{{ sendError }}</p>
      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-else-if="!jobs" class="muted">{{ t('tennis.loading') }}</p>
      <div v-else-if="!jobs.length" class="panel empty">
        <b>{{ t('tennis.home.empty') }}</b>
        <small>{{ t('tennis.home.emptyHelp') }}</small>
        <ul>
          <li v-for="k in padel ? FILM.filter((x) => x !== 'whole') : FILM" :key="k">{{ t(`tennis.film.${k}`) }}</li>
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
            <span class="badge" :class="j.status">{{ t(`tennis.status.${j.status}`) }}</span>
          </header>
          <div v-if="j.status === 'processing' || j.status === 'queued'" class="bar">
            <i :style="{ width: `${Math.round((j.progress || 0) * 100)}%` }"></i>
          </div>
          <small v-if="timeLeft(j.left, t)">{{ timeLeft(j.left, t) }}</small>
          <div class="spread">
            <span class="go">{{ t(j.status === 'done' ? 'tennis.home.goResults' : 'tennis.home.goSetup') }} →</span>
            <button class="btn sm ghost danger" :disabled="j.status === 'processing'" @click.stop="remove(j)">
              {{ t('tennis.delete') }}
            </button>
          </div>
        </article>
      </div>
    </section>

    <section class="panel">
      <h2>{{ t('tennis.home.filmTitle') }}</h2>
      <ul class="muted">
        <li v-for="k in padel ? FILM.filter((x) => x !== 'whole') : FILM" :key="k">{{ t(`tennis.film.${k}`) }}</li>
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
