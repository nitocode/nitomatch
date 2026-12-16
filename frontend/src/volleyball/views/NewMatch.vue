<script setup lang="ts">
// A new volleyball match on one page: the video (one of the PC's, or sent from this browser), the two teams, the
// court and its net, a name. Creating it starts its analysis and opens the court's marking: the owner marks the
// court while the video is read.
import { computed, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import '../volleyball.css'
import MatchFields from '../components/MatchFields.vue'
import { api, type VideoFile } from '../lib/api'
import { engineOf, HOME } from '../lib/engine'
import { emptyForm, netOk, said } from '../lib/form'
import { megabytes, number } from '../lib/format'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()
// the version the match is analysed with, for good: that of the list the page was opened from
const version = computed(() => engineOf(route))
const videos = ref<VideoFile[]>([])
const sending = ref<{ name: string; progress: number } | null>(null)
const busy = ref(false)
const error = ref('')
const video = ref('')
const form = ref(emptyForm())
const named = ref(false)
const FILM = ['high', 'where', 'whole', 'fixed', 'light']

onMounted(async () => {
  try {
    videos.value = await api.videos()
  } catch (e) {
    error.value = (e as Error).message
  }
})

const stem = (path: string) => (path.split('/').pop() || path).replace(/\.[^.]+$/, '')
// the match takes the name of its video until the owner types one
watch(video, (path) => {
  if (!named.value) form.value.name = path ? stem(path) : ''
})

async function send(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  error.value = ''
  const room = await api.disk().catch(() => null)
  if (room && file.size > room.free_bytes) {
    error.value = t('volleyball.new.tooBig', {
      size: number(file.size / 1e9, 1),
      free: number(room.free_bytes / 1e9, 1),
    })
    input.value = ''
    return
  }
  sending.value = { name: file.name, progress: 0 }
  try {
    const done = await api.upload(file, (p) => {
      if (sending.value) sending.value.progress = p
    })
    videos.value = await api.videos().catch(() => videos.value)
    if (!videos.value.some((v) => v.path === done.path))
      videos.value = [...videos.value, { path: done.path, name: done.name, folder: 'videos', size_mb: file.size / 1e6 }]
    video.value = done.path
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    sending.value = null
    input.value = ''
  }
}

const ready = computed(() => !!video.value && !!form.value.name.trim() && netOk(form.value) && !sending.value)

async function create() {
  if (!ready.value) return
  busy.value = true
  error.value = ''
  try {
    const { id } = await api.create({ ...said(form.value), video: video.value, engine: version.value })
    // the analysis starts at once; when another one holds the computer, the match's page says so
    await api.analyse(id).catch(() => {})
    router.push({ name: 'volleyball-match', params: { id, tab: 'court' } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="container vb narrow">
    <div class="row">
      <RouterLink :to="{ name: HOME[version] }" class="btn ghost sm">← {{ t('volleyball.back') }}</RouterLink>
    </div>
    <h1>{{ t('volleyball.new.title') }} · {{ t(`volleyball.engine.${version}.name`) }}</h1>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>1 · {{ t('volleyball.new.video') }}</h2>
          <small>{{ t('volleyball.new.videoHelp') }}</small>
        </div>
      </header>
      <label class="field">
        {{ t('volleyball.new.fromPc') }}
        <select v-model="video">
          <option value="">{{ t('volleyball.choose') }}</option>
          <option v-for="v in videos" :key="v.path" :value="v.path">
            {{ v.folder }} / {{ v.name }} ({{ megabytes(v.size_mb) }})
          </option>
        </select>
      </label>
      <label class="field">
        {{ t('volleyball.new.send') }}
        <input type="file" accept="video/*" :disabled="!!sending" @change="send" />
      </label>
      <div v-if="sending" class="stack">
        <small>{{
          t('volleyball.new.sending', { name: sending.name, pct: Math.round(sending.progress * 100) })
        }}</small>
        <div class="progress thin"><div :style="{ width: sending.progress * 100 + '%' }"></div></div>
      </div>
      <details class="tips">
        <summary>{{ t('volleyball.new.tips') }}</summary>
        <ul>
          <li v-for="k in FILM" :key="k">{{ t(`volleyball.film.${k}`) }}</li>
        </ul>
      </details>
    </section>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>2 · {{ t('volleyball.new.teams') }}</h2>
          <small>{{ t('volleyball.new.teamsHelp') }}</small>
        </div>
      </header>
      <MatchFields v-model="form" />
    </section>

    <section class="panel">
      <header>
        <h2>3 · {{ t('volleyball.new.match') }}</h2>
      </header>
      <div class="two">
        <label class="field">
          {{ t('volleyball.form.name') }}
          <input v-model="form.name" maxlength="80" @input="named = true" />
        </label>
        <label class="field">
          {{ t('volleyball.form.date') }}
          <input v-model="form.date" type="date" />
        </label>
      </div>
    </section>

    <p v-if="error" class="error-box">{{ error }}</p>
    <div class="row end">
      <small>{{ t('volleyball.new.then') }}</small>
      <button class="btn primary" :disabled="!ready || busy" @click="create">
        {{ busy ? t('volleyball.new.creating') : t('volleyball.new.create') }}
      </button>
    </div>
  </main>
</template>

<style scoped>
.tips summary {
  cursor: pointer;
  color: var(--accent);
  font-size: 14px;
  font-weight: 600;
}
.tips ul {
  margin: 8px 0 0;
  padding-left: 18px;
  display: grid;
  gap: 4px;
  font-size: 14px;
  color: var(--muted);
}
</style>
