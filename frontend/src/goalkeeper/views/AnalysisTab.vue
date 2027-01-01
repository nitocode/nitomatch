<script setup lang="ts">
// The analysis of a session: start it, follow its steps, stop it; then what it found, and what was said of the
// session (goalkeeper, goal), which can be changed without reading the video again.
import { timeLeft } from '../../lib/left'
import { computed, inject, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { duration } from '../../football/lib/format'
import { api, isRunning, share, type Goal, type SessionInfo } from '../lib/api'

const props = defineProps<{ session: string; info: SessionInfo }>()
const { t } = useI18n()
const reload = inject<() => Promise<void>>('reload', async () => {})
const error = ref('')
const busy = ref(false)
const showLog = ref(false)
const job = computed(() => props.info.job)
const running = computed(() => isRunning(job.value))
const done = computed(() => share(job.value))
const analysed = computed(() => props.info.status === 'analysed')

async function start(redo = false) {
  if (redo && !confirm(t('goalkeeper.analysis.confirmRedo'))) return
  busy.value = true
  error.value = ''
  try {
    await api.analyse(props.session, redo)
    await reload()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
async function stop() {
  if (!job.value) return
  await api.cancel(job.value.id).catch((e) => (error.value = (e as Error).message))
  await reload()
}

// what was said of the session
const goals = ref<Goal[]>([])
api
  .goals()
  .then((g) => (goals.value = g))
  .catch(() => {})
const form = reactive({ name: '', keeper: '', height: '' as number | '', goal: 'eleven' })
const fill = () => {
  form.name = props.info.name
  form.keeper = props.info.goalkeeper?.name || ''
  form.height = props.info.goalkeeper?.height_m ? Math.round(props.info.goalkeeper.height_m * 100) : ''
  form.goal = props.info.goal?.format || 'eleven'
}
watch(() => props.info.id, fill, { immediate: true })
const changed = computed(
  () =>
    form.name !== props.info.name ||
    form.keeper !== (props.info.goalkeeper?.name || '') ||
    form.height !== (props.info.goalkeeper?.height_m ? Math.round(props.info.goalkeeper.height_m * 100) : '') ||
    form.goal !== (props.info.goal?.format || 'eleven'),
)
const saving = ref(false)
async function save() {
  const marked = props.info.views.some((v) => v.marked)
  if (form.goal !== (props.info.goal?.format || 'eleven') && marked && !confirm(t('goalkeeper.analysis.confirmGoal')))
    return
  saving.value = true
  error.value = ''
  try {
    await api.update(props.session, {
      name: form.name,
      goalkeeper: { name: form.keeper, height_m: form.height === '' ? null : form.height / 100 },
      goal: { format: form.goal },
    })
    await reload()
    fill()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
const kept = computed(() => props.info.sequences.filter((s) => !s.skip))
</script>

<template>
  <div class="stack big">
    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('goalkeeper.analysis.title') }}</h2>
          <small v-if="running">{{ t('goalkeeper.analysis.runningHelp') }}</small>
          <small v-else-if="analysed">{{ t('goalkeeper.analysis.doneHelp') }}</small>
          <small v-else>{{ t('goalkeeper.analysis.startHelp') }}</small>
        </div>
        <div class="row">
          <button v-if="running" class="btn danger" @click="stop">{{ t('goalkeeper.analysis.stop') }}</button>
          <button v-else-if="!analysed" class="btn primary" :disabled="busy" @click="start(false)">
            {{ t(info.status === 'new' ? 'goalkeeper.analysis.start' : 'goalkeeper.analysis.resume') }}
          </button>
          <button v-else class="btn ghost sm" :disabled="busy" @click="start(true)">
            {{ t('goalkeeper.analysis.redo') }}
          </button>
        </div>
      </header>
      <p v-if="error" class="error-box">{{ error }}</p>

      <template v-if="job">
        <div v-if="running" class="progress"><div :style="{ width: `${Math.round(done * 100)}%` }"></div></div>
        <b v-if="timeLeft(job.left, t)" role="status">{{ timeLeft(job.left, t) }}</b>
        <ol class="steps">
          <li v-for="(s, k) in job.steps" :key="k" :class="s.state">
            <span class="mark" aria-hidden="true">{{
              s.state === 'done' ? '✓' : s.state === 'failed' ? '!' : k + 1
            }}</span>
            <span class="label">{{ s.label }}</span>
            <small v-if="s.state === 'running' && s.progress != null">{{ Math.round(s.progress * 100) }} %</small>
            <small v-else-if="s.duration_s != null && s.state !== 'waiting'">{{ duration(s.duration_s) }}</small>
          </li>
        </ol>
        <p v-if="job.state === 'failed'" class="error-box">{{ job.error }}</p>
        <button class="btn ghost sm log-btn" @click="showLog = !showLog">
          {{ t(showLog ? 'goalkeeper.analysis.hideLog' : 'goalkeeper.analysis.showLog') }}
        </button>
        <pre v-if="showLog" class="log">{{ job.log.join('\n') }}</pre>
      </template>

      <div v-if="info.status !== 'new'" class="found">
        <div>
          <b>{{ duration(info.duration_s) }}</b><small>{{ t('goalkeeper.analysis.ofVideo') }}</small>
        </div>
        <div>
          <b>{{ kept.length }}</b><small>{{ t('goalkeeper.analysis.sequences', kept.length) }}</small>
        </div>
        <div>
          <b>{{ info.views.length }}</b><small>{{ t('goalkeeper.analysis.views', info.views.length) }}</small>
        </div>
      </div>
      <p v-if="analysed" class="notice">
        {{ t('goalkeeper.analysis.next') }}
        <RouterLink :to="{ name: 'goalkeeper-session', params: { id: session, tab: 'video' } }">{{
          t('goalkeeper.analysis.toVideo')
        }}</RouterLink>
        ·
        <RouterLink :to="{ name: 'goalkeeper-session', params: { id: session, tab: 'goal' } }">{{
          t('goalkeeper.analysis.toGoal')
        }}</RouterLink>
      </p>
    </section>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('goalkeeper.analysis.about') }}</h2>
          <small>{{ t('goalkeeper.analysis.aboutHelp') }}</small>
        </div>
      </header>
      <div class="two">
        <label class="field">
          {{ t('football.name') }}
          <input v-model="form.name" maxlength="80" />
        </label>
        <label class="field">
          {{ t('goalkeeper.new.goal') }}
          <select v-model="form.goal">
            <option v-for="g in goals" :key="g.id" :value="g.id">
              {{ t(`goalkeeper.goals.${g.id}.name`) }} ({{ g.width_m }} × {{ g.height_m }} m)
            </option>
          </select>
        </label>
        <label class="field">
          {{ t('goalkeeper.new.keeperName') }}
          <input v-model="form.keeper" maxlength="60" />
        </label>
        <label class="field">
          {{ t('goalkeeper.new.height') }}
          <input v-model.number="form.height" type="number" min="100" max="220" placeholder="180" />
        </label>
      </div>
      <div class="row">
        <button class="btn primary" :disabled="!changed || saving || !form.name.trim()" @click="save">
          {{ saving ? t('football.saving') : t('football.save') }}
        </button>
        <small>{{ t('goalkeeper.analysis.video', { name: info.video.name }) }}</small>
      </div>
    </section>
  </div>
</template>

<style scoped>
.big {
  gap: 16px;
}
.tight {
  gap: 3px;
}
.steps {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}
.steps li {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--muted);
}
.steps .mark {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  font-size: 12px;
  font-weight: 700;
  border: 1px solid var(--line);
  flex: none;
}
.steps .label {
  flex: 1;
}
.steps li.running {
  color: var(--text);
}
.steps li.running .mark {
  border-color: var(--accent);
  color: var(--accent);
}
.steps li.done .mark {
  border-color: var(--accent-2);
  color: var(--accent-2);
}
.steps li.failed .mark,
.steps li.cancelled .mark {
  border-color: var(--danger);
  color: var(--danger);
}
.log-btn {
  justify-self: start;
}
.found {
  display: flex;
  gap: 24px;
  flex-wrap: wrap;
}
.found div {
  display: grid;
}
.found b {
  font-size: 20px;
}
.two {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));
}
.notice a:not(.btn) {
  color: var(--accent);
  font-weight: 600;
}
</style>
