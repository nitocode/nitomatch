<script setup lang="ts">
// The analysis of a match: the job running (or the last one), the cameras (video, cut, calibration), the teams and
// what is known, then every step with its state: the analysis is taken up where it stopped.
import { computed, onMounted, onUnmounted, ref, watch as watchValue } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Lang } from '../../i18n'
import Composition from '../components/Composition.vue'
import CutPanel from '../components/CutPanel.vue'
import KnownFacts from '../components/KnownFacts.vue'
import TimingReport from '../components/TimingReport.vue'
import VideoPicker from '../components/VideoPicker.vue'
import {
  api,
  followJob,
  isRunning,
  type Camera,
  type Job,
  type MatchInfo,
  type Rate,
  type Stage,
  type Step,
} from '../lib/api'
import { clock, duration } from '../lib/format'
import { jobShare, remaining } from '../lib/progress'

const props = defineProps<{ match: string }>()
const { t, locale } = useI18n()
const info = ref<MatchInfo | null>(null)
const job = ref<Job | null>(null)
const error = ref('')
const minimap = ref(false)
/** the language of the texts on those videos: often not the language of who makes them */
const videoLang = ref<Lang>(locale.value === 'fr' ? 'fr' : 'en')
/** step keys asked again ("detect:cam2"...) */
const redo = ref<string[]>([])
/** every step with its state: done, todo, stale, redo */
const stages = ref<Stage[]>([])
const showLog = ref(false)
const stopping = ref(false)
/** the time report reloads after each job */
const refresh = ref(0)
/** seconds of computing per minute of video, per kind of step, on this PC */
const rates = ref<Record<string, Rate>>({})
let stop: (() => void) | null = null

// a notice from the browser when the job ends (the owner went away): on this PC (https or localhost) only
const canNotify = typeof Notification !== 'undefined' && window.isSecureContext
const NOTIFY_KEY = 'nitomatch.football.notify'
const asked = () => {
  try {
    return localStorage.getItem(NOTIFY_KEY) === '1'
  } catch {
    return false
  }
}
const notify = ref(canNotify && Notification.permission === 'granted' && asked())
async function askNotify() {
  if (!canNotify) return
  const answer = await Notification.requestPermission()
  notify.value = answer === 'granted'
  try {
    localStorage.setItem(NOTIFY_KEY, notify.value ? '1' : '0')
  } catch {
    /* not kept */
  }
}
function told(j: Job) {
  if (!notify.value || !info.value) return
  const ok = j.state === 'done'
  new Notification(
    t(ok ? 'football.analysis.notify.ready' : 'football.analysis.notify.stopped', { name: info.value.name }),
    {
      body: ok ? t('football.analysis.notify.readyBody') : j.error || t('football.analysis.notify.stoppedBody'),
    },
  )
}
const loadRates = () =>
  api
    .timings(props.match)
    .then((x) => {
      rates.value = x.rates || {}
    })
    .catch(() => {})

async function loadStages() {
  try {
    stages.value = await api.stages(props.match, redo.value, minimap.value)
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function load() {
  info.value = await api.match(props.match)
  if (info.value.job && isRunning(info.value.job)) watch(info.value.job.id)
  else job.value = info.value.job
  await loadStages()
}
function watch(id: string) {
  stop?.()
  let wasRunning = false
  stop = followJob(id, async (j) => {
    job.value = j
    wasRunning ||= isRunning(j)
    if (!isRunning(j)) {
      if (wasRunning) told(j)
      loadRates()
      stopping.value = false
      refresh.value++
      redo.value = []
      info.value = await api.match(props.match)
      await loadStages()
    }
  })
}
onMounted(() => {
  load().catch((e) => {
    error.value = (e as Error).message
  })
  loadRates()
})
onUnmounted(() => stop?.())
watchValue([redo, minimap], loadStages, { deep: true })

const running = computed(() => isRunning(job.value))
const share = computed(() => jobShare(job.value))
const left = computed(() => (running.value ? remaining(job.value, rates.value) : null))
const uncalibrated = computed(() => info.value?.cameras.filter((c) => !c.calibrated && !c.calibrates_itself) || [])
const todo = computed(() => stages.value.filter((s) => s.state !== 'done'))
function toggle(key: string) {
  redo.value = redo.value.includes(key) ? redo.value.filter((k) => k !== key) : [...redo.value, key]
}
const startLabel = computed(() => {
  if (!todo.value.length) return t('football.analysis.upToDate')
  return info.value?.results || stages.value.some((s) => s.state === 'done')
    ? t('football.analysis.resume', todo.value.length)
    : t('football.analysis.start')
})

async function start() {
  error.value = ''
  try {
    const j = await api.analyse(props.match, { redo: redo.value, minimap: minimap.value, video_lang: videoLang.value })
    watch(j.id)
  } catch (e) {
    error.value = (e as Error).message
  }
}
// another video for a camera, or a new camera; then its cut
/** null: closed, '': new camera, or a camera id */
const picking = ref<string | null>(null)
const pickCamera = computed(() => info.value?.cameras.find((c) => c.id === picking.value) || null)
// cutting a camera's video (an advert at the start, the warm-up...)
const cutting = ref('')
const cutCamera = computed(() => info.value?.cameras.find((c) => c.id === cutting.value))
/** a camera whose video is not on this computer (a match brought from another one): it is to be found, not changed */
const locating = computed(() => !!pickCamera.value && !pickCamera.value.video_found)
async function picked(camera: string) {
  const located = locating.value
  picking.value = null
  info.value = await api.match(props.match)
  await loadStages()
  if (!located) cutting.value = camera // what to keep of it
}
/** the match file changed: the actions are to redo */
async function factsSaved(updated: MatchInfo) {
  info.value = updated
  await loadStages()
}
async function cancel() {
  if (!job.value) return
  stopping.value = true
  try {
    job.value = await api.cancel(job.value.id)
  } catch (e) {
    error.value = (e as Error).message
    stopping.value = false
  }
}
async function cut(part: { camera: string; start: number; end: number | null }) {
  error.value = ''
  try {
    const j = await api.cut(props.match, part)
    cutting.value = ''
    watch(j.id)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  } catch (e) {
    error.value = (e as Error).message
  }
}
const kept = (c: Camera) =>
  c.cut ? `${clock(c.cut[0])} → ${c.cut[1] == null ? t('football.cut.theEnd') : clock(c.cut[1])}` : ''
const fileName = (c: Camera) => (c.source || c.file).split(/[\\/]/).pop()
const KINDS = [
  'sync',
  'detect',
  'drift',
  'calibrate',
  'teams',
  'identify',
  'scoreboard',
  'fuse',
  'events',
  'stats',
  'minimap',
  'cut',
]
/** a step named in the language of the interface, from its kind; the server's own label otherwise */
const stepName = (s: Pick<Step, 'kind' | 'camera' | 'label'>) =>
  KINDS.includes(s.kind) ? t(`football.kind.${s.kind}`) + (s.camera ? ` (${s.camera})` : '') : s.label
const jobName = (kind: string) =>
  ['analyse', 'names', 'answers', 'minimap', 'cut', 'calibrate', 'motion'].includes(kind)
    ? t(`football.job.${kind}`)
    : t('football.job.analyse')
const stepState = (s: Step) => {
  if (s.state === 'waiting' && job.value && !running.value) return t('football.state.notDone')
  return t(`football.state.${s.state}`) + (s.duration_s != null ? ` · ${duration(s.duration_s)}` : '')
}
const jobBadge = computed(() => (job.value?.state === 'done' ? 'done' : running.value ? 'processing' : 'error'))
const yesNo = (v: boolean) => t(v ? 'football.yes' : 'football.no')
</script>

<template>
  <div class="fb">
    <p v-if="error" class="error-box">{{ error }}</p>
    <template v-if="info">
      <div class="spread">
        <div class="stack">
          <h2>{{ t('football.analysis.title') }}</h2>
          <small>{{ t('football.analysis.help') }}</small>
        </div>
        <div class="row">
          <RouterLink
            v-if="info.results"
            class="btn"
            :to="{ name: 'football-match', params: { id: match, tab: 'results' } }"
          >
            {{ t('football.next.results') }}
          </RouterLink>
          <!-- one place, one width: "stop" takes the place of "start" without moving -->
          <button v-if="running" class="btn danger main" :disabled="stopping" @click="cancel">
            {{ stopping ? t('football.analysis.stopping') : `■ ${t('football.analysis.stop')}` }}
          </button>
          <button v-else class="btn primary main" :disabled="!todo.length" @click="start">{{ startLabel }}</button>
        </div>
      </div>

      <section v-if="job" class="panel hud">
        <header>
          <h3>{{ jobName(job.kind) }}</h3>
          <span class="badge" :class="jobBadge">
            {{ running ? t('football.state.running') : t(`football.state.${job.state}`) }} ·
            {{ duration(job.duration_s) }}
          </span>
        </header>
        <div v-if="running" class="overall">
          <div class="spread">
            <div class="big-pct">{{ Math.round(share * 100) }}<span>%</span></div>
            <small>
              {{
                left
                  ? t(left.sure ? 'football.analysis.left' : 'football.analysis.leftAtLeast', {
                      time: duration(left.seconds),
                    })
                  : t('football.analysis.measuring')
              }}
            </small>
          </div>
          <div class="progress"><div :style="{ width: `${share * 100}%` }"></div></div>
          <div class="spread">
            <small>{{ t('football.analysis.canClose') }}</small>
            <button v-if="canNotify && !notify" class="btn sm" @click="askNotify">
              🔔 {{ t('football.analysis.notify.ask') }}
            </button>
            <small v-else-if="notify">🔔 {{ t('football.analysis.notify.on') }}</small>
          </div>
        </div>
        <ol class="stages">
          <li v-for="(s, k) in job.steps" :key="k" :class="s.state">
            <div class="spread">
              <span>{{ stepName(s) }}</span><small>{{ stepState(s) }}</small>
            </div>
            <div v-if="s.state === 'running' && s.progress != null" class="progress thin">
              <div :style="{ width: s.progress * 100 + '%' }"></div>
            </div>
          </li>
        </ol>
        <pre v-if="job.error" class="error-box err">{{ job.error }}</pre>
        <p v-if="['cancelled', 'failed'].includes(job.state)" class="notice">{{ t('football.analysis.kept') }}</p>
        <p v-if="job.state === 'done' && job.kind === 'cut'" class="notice">{{ t('football.analysis.afterCut') }}</p>
        <p v-else-if="job.state === 'done' && job.kind === 'motion'" class="notice">
          {{ t('football.analysis.afterMotion') }}
        </p>
        <div v-else-if="job.state === 'done'" class="row">
          <RouterLink class="btn primary" :to="{ name: 'football-match', params: { id: match, tab: 'players' } }">{{
            t('football.next.names')
          }}</RouterLink>
          <RouterLink class="btn" :to="{ name: 'football-match', params: { id: match, tab: 'tag' } }">{{
            t('football.analysis.tagOnVideo')
          }}</RouterLink>
          <RouterLink class="btn" :to="{ name: 'football-match', params: { id: match, tab: 'results' } }">{{
            t('football.steps.results')
          }}</RouterLink>
        </div>
        <div class="row">
          <button class="btn ghost sm" @click="showLog = !showLog">
            {{ showLog ? t('football.analysis.hideLog') : t('football.analysis.showLog') }}
          </button>
        </div>
        <pre v-if="showLog" class="log">{{ job.log.join('\n') }}</pre>
      </section>

      <section class="panel">
        <h3>{{ t('football.analysis.cameras') }}</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{{ t('football.analysis.col.camera') }}</th>
                <th>{{ t('football.analysis.col.video') }}</th>
                <th>{{ t('football.analysis.col.offset') }}</th>
                <th>{{ t('football.analysis.col.calibrated') }}</th>
                <th>{{ t('football.analysis.col.detected') }}</th>
                <th>{{ t('football.analysis.col.players') }}</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="c in info.cameras" :key="c.id">
                <td>
                  <b>{{ c.id }}</b>
                </td>
                <td class="file">
                  {{ fileName(c) }}
                  <span v-if="!c.video_found" class="badge error">{{ t('football.analysis.notFound') }}</span>
                  <span v-if="c.cut" class="badge">{{ kept(c) }}</span>
                </td>
                <td>
                  {{
                    c.offset_s == null
                      ? t('football.analysis.offsetAuto')
                      : `${c.offset_s >= 0 ? '+' : ''}${c.offset_s} s`
                  }}
                </td>
                <td>
                  <span
                    v-if="!c.calibrated && c.calibrates_itself"
                    class="badge done"
                    :title="t('football.analysis.selfCalibratedHelp')"
                    >{{ t('football.analysis.selfCalibrated') }}</span
                  >
                  <span v-else class="badge" :class="c.calibrated ? 'done' : 'uploaded'">{{
                    yesNo(c.calibrated)
                  }}</span>
                  <span v-if="c.follows" class="badge" :title="t('football.analysis.followsHelp')">{{
                    t('football.analysis.follows')
                  }}</span>
                  <span
                    v-else-if="c.drift?.moved"
                    class="badge"
                    :title="
                      t('football.analysis.movedHelp', {
                        turns: c.drift.turns,
                        deg: c.drift.max_deg,
                        shakes: c.drift.shakes,
                      })
                    "
                  >
                    {{ t('football.analysis.moved', { px: Math.round(c.drift.max_px ?? 0) }) }}
                  </span>
                </td>
                <td>
                  <span class="badge" :class="c.detected ? 'done' : 'uploaded'">{{ yesNo(c.detected) }}</span>
                </td>
                <td>
                  <span class="badge" :class="c.identified ? 'done' : 'uploaded'">{{ yesNo(c.identified) }}</span>
                </td>
                <td>
                  <div class="row actions">
                    <button
                      class="btn sm"
                      :class="{ primary: !c.video_found }"
                      :disabled="running"
                      @click="picking = picking === c.id ? null : c.id"
                    >
                      {{ c.video_found ? t('football.analysis.col.video') : t('football.analysis.locate') }}
                    </button>
                    <button class="btn sm" :disabled="running" @click="cutting = cutting === c.id ? '' : c.id">
                      {{ t('football.cut.do') }}
                    </button>
                    <RouterLink
                      class="btn sm"
                      :class="{ primary: !c.calibrated }"
                      :to="{ name: 'football-match', params: { id: match, tab: 'calibrate', arg: c.id } }"
                    >
                      {{ c.calibrated ? t('football.analysis.recalibrate') : t('football.analysis.calibrate') }}
                    </RouterLink>
                  </div>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="row">
          <button class="btn sm" :disabled="running" @click="picking = picking === '' ? null : ''">
            + {{ t('football.picker.add') }}
          </button>
        </div>
        <p v-for="w in info.warnings || []" :key="w" class="notice warn">{{ w }}</p>
        <p v-if="uncalibrated.length" class="notice">{{ t('football.analysis.calibrateHelp') }}</p>
        <small class="muted">{{ t('football.analysis.cutHelp') }}</small>
      </section>

      <VideoPicker
        v-if="picking !== null"
        :key="picking"
        :match="match"
        :camera="pickCamera"
        :locate="locating"
        @chosen="picked"
        @close="picking = null"
      />
      <CutPanel
        v-if="cutCamera"
        :key="cutCamera.id"
        :camera="cutCamera"
        :busy="running"
        @cut="cut"
        @close="cutting = ''"
      />

      <Composition :key="`c${refresh}`" :match="match" :info="info" :busy="running" @saved="factsSaved" />
      <KnownFacts :match="match" :info="info" :busy="running" @saved="factsSaved" />

      <section class="panel">
        <header>
          <div class="stack">
            <h3>{{ t('football.analysis.steps') }}</h3>
            <small>{{ t('football.analysis.stepsHelp') }}</small>
          </div>
        </header>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{{ t('football.timing.step') }}</th>
                <th>{{ t('football.analysis.col.state') }}</th>
                <th>{{ t('football.analysis.col.redo') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="s in stages" :key="s.key">
                <td>{{ stepName(s) }}</td>
                <td>
                  <span class="badge" :class="s.state === 'done' ? 'done' : 'uploaded'">{{
                    t(`football.stage.${s.state}`)
                  }}</span>
                </td>
                <td>
                  <input
                    type="checkbox"
                    class="tick"
                    :checked="redo.includes(s.key)"
                    :disabled="running"
                    :aria-label="t('football.analysis.redo', { step: stepName(s) })"
                    @change="toggle(s.key)"
                  />
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <label class="check"><input v-model="minimap" type="checkbox" /> {{ t('football.analysis.minimap') }}</label>
        <label v-if="minimap" class="video-lang">
          <span>{{ t('football.videoLang') }}</span>
          <select v-model="videoLang" class="pick">
            <option value="fr">Français</option>
            <option value="en">English</option>
          </select>
          <small class="muted">{{ t('football.videoLangHint') }}</small>
        </label>
      </section>

      <TimingReport :match="match" :refresh="refresh" />
    </template>
    <p v-else-if="!error" class="muted">{{ t('football.loading') }}</p>
  </div>
</template>

<style scoped>
.video-lang {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  margin-left: 26px;
}
.video-lang .pick {
  width: auto;
}
.video-lang small {
  flex-basis: 100%;
}
/* the same width whatever it says: nothing moves under the cursor */
.main {
  min-width: 230px;
}
.overall {
  display: grid;
  gap: 10px;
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
  gap: 8px;
}
.stages li {
  color: var(--dim);
  padding-left: 22px;
  position: relative;
  display: grid;
  gap: 4px;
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
.stages li.running {
  color: var(--accent);
  font-weight: 600;
}
.stages li.done {
  color: var(--accent-2);
}
.stages li.done::before {
  background: currentColor;
}
.stages li.failed {
  color: var(--danger);
}
.err {
  white-space: pre-wrap;
  font-family: inherit;
  margin: 0;
}
.file {
  max-width: 300px;
  overflow: hidden;
  text-overflow: ellipsis;
}
.actions {
  flex-wrap: nowrap;
}
.tick {
  accent-color: var(--accent);
  width: 16px;
  height: 16px;
}
</style>
