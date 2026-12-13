<script setup lang="ts">
// A new goalkeeper session on one page: the video (one of the PC's, or sent from this browser), the goal, the
// goalkeeper, a name. Creating it starts its analysis.
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { api as football, type VideoFile } from '../../football/lib/api'
import { num } from '../../football/lib/format'
import '../../football/football.css'
import { api, type Goal } from '../lib/api'

const { t } = useI18n()
const router = useRouter()
const videos = ref<VideoFile[]>([])
const goals = ref<Goal[]>([])
const sending = ref<{ name: string; progress: number } | null>(null)
const busy = ref(false)
const error = ref('')
const form = reactive({
  video: '',
  name: '',
  date: new Date().toISOString().slice(0, 10),
  keeper: '',
  height: '' as number | '',
  goal: 'eleven',
})
const named = ref(false)

onMounted(async () => {
  try {
    ;[videos.value, goals.value] = await Promise.all([football.videos(), api.goals()])
  } catch (e) {
    error.value = (e as Error).message
  }
})

const stem = (path: string) => (path.split('/').pop() || path).replace(/\.[^.]+$/, '')
// the session takes the name of its video until the owner types one
watch(
  () => form.video,
  (path) => {
    if (!named.value) form.name = path ? stem(path) : ''
  },
)

async function send(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  error.value = ''
  const room = await football.disk().catch(() => null)
  if (room && file.size > room.free_bytes) {
    error.value = t('football.new.tooBig', { size: num(file.size / 1e9), free: num(room.free_bytes / 1e9) })
    return
  }
  sending.value = { name: file.name, progress: 0 }
  try {
    const done = await football.upload(file, (p) => {
      if (sending.value) sending.value.progress = p
    })
    videos.value = await football.videos()
    form.video = done.path
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    sending.value = null
    input.value = ''
  }
}

const heightOk = computed(() => form.height === '' || (form.height >= 100 && form.height <= 220))
const ready = computed(() => !!form.video && !!form.name.trim() && heightOk.value && !sending.value)

async function create() {
  if (!ready.value) return
  busy.value = true
  error.value = ''
  try {
    const { id } = await api.create({
      name: form.name.trim(),
      video: form.video,
      date: form.date || null,
      goalkeeper: { name: form.keeper.trim(), height_m: form.height === '' ? null : form.height / 100 },
      goal: { format: form.goal },
    })
    // the analysis starts at once; when another one holds the computer, the session's page says so
    await api.analyse(id).catch(() => {})
    router.push({ name: 'goalkeeper-session', params: { id, tab: 'analysis' } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="container fb narrow">
    <div class="row">
      <RouterLink :to="{ name: 'goalkeeper-home' }" class="btn ghost sm">← {{ t('goalkeeper.back') }}</RouterLink>
    </div>
    <h1>{{ t('goalkeeper.new.title') }}</h1>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>1 · {{ t('goalkeeper.new.video') }}</h2>
          <small>{{ t('goalkeeper.new.videoHelp') }}</small>
        </div>
      </header>
      <label class="field">
        {{ t('football.picker.fromPc') }}
        <select v-model="form.video">
          <option value="">{{ t('football.choose') }}</option>
          <option v-for="v in videos" :key="v.path" :value="v.path">
            {{ v.folder }} / {{ v.name }} ({{ t('football.megabytes', { n: v.size_mb }) }})
          </option>
        </select>
      </label>
      <label class="field">
        {{ t('football.picker.send') }}
        <input type="file" accept="video/*" :disabled="!!sending" @change="send" />
      </label>
      <div v-if="sending" class="stack">
        <small>{{
          t('football.picker.sending', { name: sending.name, pct: Math.round(sending.progress * 100) })
        }}</small>
        <div class="progress thin"><div :style="{ width: sending.progress * 100 + '%' }"></div></div>
      </div>
      <details class="tips">
        <summary>{{ t('goalkeeper.new.tips.title') }}</summary>
        <ul>
          <li v-for="k in ['where', 'fixed', 'frame', 'quality', 'edited']" :key="k">
            {{ t(`goalkeeper.new.tips.${k}`) }}
          </li>
        </ul>
      </details>
    </section>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>2 · {{ t('goalkeeper.new.goal') }}</h2>
          <small>{{ t('goalkeeper.new.goalHelp') }}</small>
        </div>
      </header>
      <div class="goals">
        <button
          v-for="g in goals"
          :key="g.id"
          type="button"
          class="goal"
          :class="{ on: form.goal === g.id }"
          @click="form.goal = g.id"
        >
          <svg viewBox="0 0 80 34" aria-hidden="true">
            <rect
              :x="40 - (g.width_m / 7.32) * 34"
              :y="30 - (g.height_m / 2.44) * 24"
              :width="(g.width_m / 7.32) * 68"
              :height="(g.height_m / 2.44) * 24"
              fill="none"
              stroke="currentColor"
              stroke-width="2.4"
            />
            <path d="M2 30 H78" stroke="currentColor" stroke-width="1" opacity="0.5" />
          </svg>
          <b>{{ t(`goalkeeper.goals.${g.id}.name`) }}</b>
          <small>{{ num(g.width_m, 2) }} × {{ num(g.height_m, 2) }} m</small>
        </button>
      </div>
    </section>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>3 · {{ t('goalkeeper.new.keeper') }}</h2>
          <small>{{ t('goalkeeper.new.keeperHelp') }}</small>
        </div>
      </header>
      <div class="two">
        <label class="field">
          {{ t('goalkeeper.new.keeperName') }} {{ t('football.optional') }}
          <input v-model="form.keeper" maxlength="60" />
        </label>
        <label class="field">
          {{ t('goalkeeper.new.height') }} {{ t('football.optional') }}
          <input v-model.number="form.height" type="number" min="100" max="220" placeholder="180" />
        </label>
      </div>
      <p v-if="!heightOk" class="error-box">{{ t('goalkeeper.new.heightRange') }}</p>
    </section>

    <section class="panel">
      <header>
        <h2>4 · {{ t('goalkeeper.new.session') }}</h2>
      </header>
      <div class="two">
        <label class="field">
          {{ t('football.name') }}
          <input v-model="form.name" maxlength="80" @input="named = true" />
        </label>
        <label class="field">
          {{ t('goalkeeper.new.date') }}
          <input v-model="form.date" type="date" />
        </label>
      </div>
    </section>

    <p v-if="error" class="error-box">{{ error }}</p>
    <div class="row end">
      <button class="btn primary" :disabled="!ready || busy" @click="create">
        {{ busy ? t('goalkeeper.new.creating') : t('goalkeeper.new.create') }}
      </button>
    </div>
  </main>
</template>

<style scoped>
.narrow {
  max-width: 820px;
}
.tight {
  gap: 3px;
}
.two {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));
}
.goals {
  display: grid;
  gap: 10px;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
}
.goal {
  display: grid;
  gap: 4px;
  justify-items: center;
  padding: 12px 8px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: none;
  color: var(--muted);
  font: inherit;
  cursor: pointer;
}
.goal svg {
  width: 96px;
}
.goal b {
  color: var(--text);
}
.goal.on {
  border-color: var(--accent);
  color: var(--accent);
  background: rgba(79, 216, 255, 0.06);
}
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
.end {
  justify-content: flex-end;
}
</style>
