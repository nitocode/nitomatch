<script setup lang="ts">
// The videos of the match with the pitch seen from above drawn live in their corner (players, names, ball,
// actions): one camera, or all of them side by side and in step (the first one leads, the others follow it with
// their time offset); the list of actions to jump to, on the right of the video on a wide screen (from one action
// to the next without scrolling), under it on a phone; a clip of one camera exported as a video to share.
// The actions are corrected here too: a pencil on each one says what really happened, an action the analysis
// missed is added at the video's time, and the bar under the list computes the actions and the statistics again
// (seconds: the videos are not read).
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Lang } from '../../i18n'
import PendingBar from '../../components/match/PendingBar.vue'
import ReviewLayout from '../../components/match/ReviewLayout.vue'
import type { ReviewMark } from '../../lib/review'
import ActionEditor from '../components/ActionEditor.vue'
import ActionsList from '../components/ActionsList.vue'
import CorrectionsList from '../components/CorrectionsList.vue'
import { api, followJob, isRunning, type Job, type MatchEvent, type Positions } from '../lib/api'
import { bare, landsOn, type Correction, type Corrections } from '../lib/corrections'
import { shareOrDownload } from '../../lib/exporting'
import { clock, duration } from '../lib/format'
import { actionsAt, at, placeAt, shortLabels, topView, type Dot } from '../lib/pitch'

/** arg: a match second to start at */
const props = defineProps<{ match: string; arg?: string }>()
const { t, locale } = useI18n()
/** an action clicked: the video starts this long before it, to see it coming */
const LEAD_S = 5
const data = ref<Positions | null>(null)
/** a camera id, or 'all' */
const camera = ref('')
const overlay = ref(true)
const names = ref(true)
const size = ref(0.34)
/** the grass of the top view: lower = more of the video behind it */
const opacity = ref(0.5)
const error = ref('')
const clip = ref(30)
/** the language of the texts on the clip: often not the language of who shares it */
const videoLang = ref<Lang>(locale.value === 'fr' ? 'fr' : 'en')
const clipCamera = ref('')
const job = ref<Job | null>(null)
/** the leading video's own time (currentTime itself is not reactive) */
const now = ref(0)
const length = ref(0)
const playing = ref(false)
const rate = ref(1)
const stage = ref<HTMLElement | null>(null)
/** camera id -> width / height of its video, known once it is loaded */
const aspects = reactive<Record<string, number>>({})
const videos: Record<string, HTMLVideoElement> = {}
const canvases: Record<string, HTMLCanvasElement> = {}
let frame = 0
let stop: (() => void) | null = null

const CAMERA_KEY = 'nitomatch.football.video.camera'
const remembered = () => {
  try {
    return localStorage.getItem(CAMERA_KEY)
  } catch {
    return null
  }
}
const startAt = () =>
  props.arg != null && props.arg !== '' && !Number.isNaN(Number(props.arg)) ? Number(props.arg) : null
onMounted(async () => {
  try {
    data.value = await api.positions(props.match)
    const all = Object.keys(data.value.cameras)
    const kept = remembered()
    camera.value =
      kept === 'all' && all.length > 1 ? 'all' : kept && all.includes(kept) ? kept : all.length > 1 ? 'all' : all[0]
    clipCamera.value = all[0]
    draw()
    loadFix()
    await nextTick() // the videos are in the page
    const s = startAt()
    if (s != null) seek(s)
  } catch (e) {
    error.value = (e as Error).message
  }
})
onUnmounted(() => {
  cancelAnimationFrame(frame)
  stop?.()
  stopFix?.()
})
watch(camera, (c) => {
  try {
    localStorage.setItem(CAMERA_KEY, c)
  } catch {
    /* private window: not kept */
  }
  if (c !== 'all') clipCamera.value = c
})

const ids = computed(() => Object.keys(data.value?.cameras || {}))
const shown = computed(() => (camera.value === 'all' ? ids.value : camera.value ? [camera.value] : []))
const several = computed(() => shown.value.length > 1)
const lead = computed(() => shown.value[0])
const offset = (id: string) => data.value?.cameras[id]?.offset_s || 0
const labels = computed(() => (data.value ? shortLabels(data.value.players) : {}))
const events = computed(() => data.value?.events || [])
const teams = computed(() => data.value?.teams || [])
const labelOf = (id: string) => labels.value[id] || id
const matchTime = computed(() => now.value + offset(lead.value))

/** px: the top bar of the app stays on top of the page (the video is not scrolled under it) */
const BAR = 60

// ---- the owner's corrections of the actions: saved at once in the match file, computed when he asks
const fix = ref<Corrections | null>(null)
/** what the column beside the video lists */
const pane = ref<'actions' | 'corrections'>('actions')
/** the action whose editor is open */
const editing = ref<MatchEvent | null>(null)
/** an action is being added, at this match second */
const adding = ref<number | null>(null)
const saving = ref(false)
const fixError = ref('')
const fixDone = ref('')
const fixJob = ref<Job | null>(null)
let stopFix: (() => void) | null = null
async function loadFix() {
  try {
    fix.value = await api.corrections(props.match)
  } catch {
    fix.value = null // the list stays, without its pencils
  }
}
const canFix = computed(() => !!fix.value?.positions)
const people = computed(() =>
  Object.entries(data.value?.players || {}).map(([id, p]) => ({ id, name: p.name, team: p.team })),
)
const aboutAction = (e: MatchEvent) => (fix.value?.corrections || []).filter((c) => landsOn(c, e))
function markOf(e: MatchEvent): ReviewMark | null {
  const mine = aboutAction(e)
  if (mine.some((c) => c.state === 'pending')) return 'pending'
  if (mine.some((c) => c.state === 'failed')) return 'failed'
  return e.reviewed ? 'reviewed' : null
}
const pause = () => videos[lead.value]?.pause()
function edit(e: MatchEvent) {
  editing.value = editing.value === e ? null : e
  adding.value = null
  if (editing.value) pause()
}
function add() {
  pause()
  editing.value = null
  pane.value = 'actions'
  adding.value = matchTime.value
}
async function store(next: Correction[]) {
  saving.value = true
  fixError.value = ''
  try {
    fix.value = await api.saveCorrections(props.match, next)
    editing.value = null
    adding.value = null
    fixDone.value = ''
  } catch (e) {
    fixError.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
const saved = () => (fix.value?.corrections || []).map(bare)
// an action keeps one correction that says all of it: the new one takes the place of those that were about it
const saveFor = (e: MatchEvent, next: Correction[]) =>
  store([...(fix.value?.corrections || []).filter((c) => !landsOn(c, e)).map(bare), ...next])
const saveNew = (next: Correction[]) => store([...saved(), ...next])
const takeBack = (index: number) => store(saved().filter((_, i) => i !== index))
async function recompute() {
  fixError.value = ''
  fixDone.value = ''
  try {
    const started = await api.actions(props.match)
    fixJob.value = started
    stopFix?.()
    stopFix = followJob(
      started.id,
      async (state) => {
        fixJob.value = state
        if (state.state === 'done') {
          const { events: found } = await api.events(props.match)
          if (data.value) data.value = { ...data.value, events: found }
          editing.value = null
          await loadFix()
          fixDone.value = t('football.fix.done', { time: duration(state.duration_s) })
        } else if (state.state === 'failed') {
          fixError.value = state.error || t('football.fix.failed')
        }
      },
      700,
    )
  } catch (e) {
    fixError.value = (e as Error).message
  }
}
const fixRunning = computed(() => isRunning(fixJob.value))
const fixProgress = computed(() => {
  const steps = fixJob.value?.steps || []
  return steps.length ? steps.filter((s) => s.state === 'done').length / steps.length : 0
})

// a match second -> each video there (a camera's own time is the match time minus its offset)
function seek(s: number, scroll = false) {
  for (const id of shown.value) {
    const v = videos[id]
    if (!v) continue
    const go = () => {
      v.currentTime = Math.max(0, s - offset(id))
    }
    if (v.readyState >= 1) go()
    else v.addEventListener('loadedmetadata', go, { once: true })
  }
  if (scroll) {
    // the video back in sight when part of it is not (the list is under it on a phone)
    nextTick(() => {
      const box = stage.value?.getBoundingClientRect()
      if (box && (box.top < BAR - 12 || box.bottom > window.innerHeight))
        stage.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    })
  }
}
watch(
  () => props.arg,
  () => {
    const s = startAt()
    if (s != null) seek(s)
  },
)
watch(shown, async (_, before) => {
  // another camera choice: the new videos start where we were
  if (!before?.length) return // the first videos of the page: the link's second, if any (onMounted)
  const s = matchTime.value
  await nextTick()
  seek(s)
})
const fromList = (s: number) => seek(Math.max(0, s - LEAD_S), true)

// shared controls when several videos play together
function toggle() {
  const v = videos[lead.value]
  if (!v) return
  if (v.paused) v.play().catch(() => {})
  else v.pause()
}
function jump(ds: number) {
  const v = videos[lead.value]
  if (v) v.currentTime = Math.max(0, Math.min(v.duration || Infinity, v.currentTime + ds))
}
function scrub(e: Event) {
  const v = videos[lead.value]
  if (v) v.currentTime = Number((e.target as HTMLInputElement).value)
}
watch(rate, (r) => {
  const v = videos[lead.value]
  if (v) v.playbackRate = r
})

// the others follow the leading video: play, pause, speed, and their time when they drift
function follow() {
  const master = videos[lead.value]
  if (!master) return
  for (const id of shown.value.slice(1)) {
    const v = videos[id]
    if (!v || v.readyState < 1) continue
    if (v.playbackRate !== master.playbackRate) v.playbackRate = master.playbackRate
    const want = master.currentTime + offset(lead.value) - offset(id)
    if (!v.seeking && Math.abs(v.currentTime - want) > (master.paused ? 0.05 : 0.3)) v.currentTime = Math.max(0, want)
    if (master.paused && !v.paused) v.pause()
    if (!master.paused && v.paused && want < (v.duration || Infinity)) v.play().catch(() => {})
  }
}

function drawOne(id: string) {
  const v = videos[id]
  const c = canvases[id]
  const d = data.value
  if (!v || !c || !d) return
  const cam = d.cameras[id]
  const view = topView({
    length: d.pitch.length_m,
    width: d.pitch.width_m,
    goal: d.pitch.goal_width_m,
    widthPx: Math.round(v.clientWidth * size.value),
    cameraXY: cam.position,
  })
  const ratio = window.devicePixelRatio || 1
  if (c.width !== Math.round(view.width * ratio)) {
    c.width = Math.round(view.width * ratio)
    c.height = Math.round(view.height * ratio)
    c.style.width = view.width + 'px'
    c.style.height = view.height + 'px'
  }
  const ctx = c.getContext('2d')
  if (!ctx) return
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  const s = v.currentTime + cam.offset_s
  const colours = d.colours
  const players: Dot[] = []
  for (const [pid, p] of Object.entries(d.players)) {
    const xy = placeAt(p.rows, s) // never blinking: a player lost for a moment is drawn lighter where he goes
    if (!xy) continue
    const keeper = p.role === 'goalkeeper'
    players.push({
      x: xy.x,
      y: xy.y,
      lost: xy.lost,
      keeper,
      label: labels.value[pid],
      colour: colours[keeper ? `${p.team}-goalkeeper` : (p.team ?? '')] || '#b4b4b4',
    })
  }
  const ball = at(d.ball, s, 0.15)
  const trail: [number, number][] = []
  for (let dt = -1; dt < 0; dt += 0.1) {
    const xy = at(d.ball, s + dt, 0.15)
    if (xy) trail.push(xy)
  }
  if (ball) trail.push(ball)
  view.drawOverlay(ctx, {
    players,
    ball,
    trail,
    labels: names.value,
    opacity: opacity.value,
    actions: actionsAt(events.value, s, (team) => colours[team ?? ''] || '#b4b4b4'),
  })
}

// where the leading video is, and the others in step: on each frame drawn, on the leading video's own events
// (play, pause, a jump, the speed) and every quarter of a second (a hidden tab draws no frames)
function keep() {
  if (!data.value) return
  const master = videos[lead.value]
  if (master) {
    now.value = master.currentTime
    length.value = master.duration || 0
    playing.value = !master.paused
  }
  if (several.value) follow()
}
function draw() {
  frame = requestAnimationFrame(draw)
  if (!data.value) return
  keep()
  if (overlay.value) for (const id of shown.value) drawOne(id)
}
const ticking = window.setInterval(keep, 250)
onUnmounted(() => clearInterval(ticking))
const WATCHED = ['play', 'pause', 'seeked', 'ratechange']
let listened: HTMLVideoElement | null = null
watch(
  lead,
  async (id) => {
    await nextTick()
    for (const e of WATCHED) listened?.removeEventListener(e, keep)
    listened = videos[id] || null
    for (const e of WATCHED) listened?.addEventListener(e, keep)
  },
  { immediate: true },
)
const setVideo = (id: string, el: unknown) => {
  if (el) videos[id] = el as HTMLVideoElement
  else delete videos[id]
}
const setCanvas = (id: string, el: unknown) => {
  if (el) canvases[id] = el as HTMLCanvasElement
  else delete canvases[id]
}
const loaded = (id: string, e: Event) => {
  const v = e.target as HTMLVideoElement
  if (v.videoHeight) aspects[id] = v.videoWidth / v.videoHeight
}

async function exportClip() {
  error.value = ''
  try {
    const id = clipCamera.value
    const start = Math.max(0, Math.floor(matchTime.value - offset(id)))
    const j = await api.minimap(props.match, {
      camera: id,
      start,
      duration: clip.value || null,
      video_lang: videoLang.value,
    })
    job.value = j
    stop = followJob(j.id, (state) => {
      job.value = { ...state, result: j.result }
    })
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function share() {
  const result = job.value?.result
  if (!result) return
  const blob = await (await fetch(result)).blob()
  await shareOrDownload(blob, result.split('/').pop() || 'clip.mp4', 'NitoMatch')
}
const running = computed(() => isRunning(job.value))
const progress = computed(() => job.value?.steps?.[0]?.progress || 0)
async function cancelClip() {
  if (!job.value) return
  try {
    job.value = { ...(await api.cancel(job.value.id)), result: job.value.result }
  } catch (e) {
    error.value = (e as Error).message
  }
}
</script>

<template>
  <div class="fb">
    <p v-if="error" class="error-box">{{ error }}</p>
    <template v-if="data">
      <ReviewLayout :side="events.length > 0 || canFix">
        <template #default="{ sideways }">
          <div class="spread">
            <h2>{{ t('football.tabs.video') }}</h2>
            <div class="seg sm" role="group" :aria-label="t('football.analysis.col.camera')">
              <button v-for="id in ids" :key="id" :class="{ on: camera === id }" @click="camera = id">{{ id }}</button>
              <button v-if="ids.length > 1" :class="{ on: camera === 'all' }" @click="camera = 'all'">
                {{ t('football.video.allCameras', { n: ids.length }) }}
              </button>
            </div>
          </div>
          <div ref="stage" class="stage" :class="{ several, sideways }">
            <div v-for="id in shown" :key="id" class="player" :style="{ '--aspect': aspects[id] || 16 / 9 }">
              <video
                :ref="(el) => setVideo(id, el)"
                :src="data.cameras[id].video_url"
                :controls="!several"
                :muted="several"
                playsinline
                preload="metadata"
                @loadedmetadata="loaded(id, $event)"
              ></video>
              <canvas
                v-show="overlay"
                :ref="(el) => setCanvas(id, el)"
                class="minimap"
                :aria-label="t('football.video.topView')"
              ></canvas>
              <span v-if="several" class="cam-name">{{ id }}</span>
            </div>
          </div>
          <div v-if="several" class="controls">
            <button class="btn sm" :aria-label="playing ? t('football.pause') : t('football.play')" @click="toggle">
              {{ playing ? '❚❚' : '▶' }}
            </button>
            <button class="btn sm" :aria-label="t('football.tag.back5')" @click="jump(-5)">−5 s</button>
            <button class="btn sm" :aria-label="t('football.tag.forward5')" @click="jump(5)">+5 s</button>
            <input
              type="range"
              class="seek"
              min="0"
              :max="length || 0"
              step="0.1"
              :value="now"
              :aria-label="t('football.tag.moment')"
              @input="scrub"
            />
            <span class="time">{{ clock(matchTime) }} / {{ clock(length + offset(lead)) }}</span>
            <select v-model.number="rate" class="pick" :aria-label="t('football.video.speed')">
              <option :value="0.5">×0.5</option>
              <option :value="1">×1</option>
              <option :value="2">×2</option>
            </select>
          </div>

          <div class="row options">
            <label class="check"
              ><input v-model="overlay" type="checkbox" /> {{ t('football.video.topViewShort') }}</label
            >
            <label class="check"><input v-model="names" type="checkbox" /> {{ t('football.video.names') }}</label>
            <label class="row"
              >{{ t('football.video.size') }}
              <input v-model.number="size" type="range" min="0.22" max="0.6" step="0.02" class="range"
            /></label>
            <label class="row">
              {{ t('football.video.pitch') }}
              <input
                v-model.number="opacity"
                type="range"
                min="0.15"
                max="0.9"
                step="0.05"
                class="range"
                :aria-label="t('football.video.opacity')"
              />
            </label>
          </div>
        </template>

        <template #side="{ sideways }">
          <header class="side-head">
            <div class="spread">
              <div class="seg sm" role="group">
                <button :class="{ on: pane === 'actions' }" @click="pane = 'actions'">
                  {{ t('football.results.actions') }}
                </button>
                <button v-if="canFix" :class="{ on: pane === 'corrections' }" @click="pane = 'corrections'">
                  {{ t('football.fix.corrections') }} <span class="n">{{ fix?.corrections.length || 0 }}</span>
                </button>
              </div>
              <button
                v-if="canFix"
                class="btn sm"
                :title="t('football.fix.addHelp', { time: clock(matchTime) })"
                @click="add"
              >
                ＋ {{ t('football.fix.add') }}
              </button>
            </div>
            <small v-if="pane === 'actions'">
              {{ t('football.video.clickAction', { s: LEAD_S })
              }}<template v-if="canFix"> · {{ t('football.fix.pencil') }}</template>
            </small>
            <small v-else>{{ t('football.fix.listHelp') }}</small>
          </header>
          <div class="side-body">
            <div v-if="adding !== null" class="adding">
              <ActionEditor
                :event="null"
                :t="adding"
                :players="people"
                :teams="teams"
                :events="events"
                :saving="saving"
                @save="saveNew"
                @cancel="adding = null"
              />
            </div>
            <ActionsList
              v-show="pane === 'actions'"
              :events="events"
              :teams="teams"
              :label="labelOf"
              :now="matchTime"
              height="300px"
              :fill="sideways"
              :editable="canFix"
              :open="editing"
              :mark="markOf"
              @seek="fromList"
              @edit="edit"
            >
              <template #editor="{ event }">
                <ActionEditor
                  :key="`${event.type}-${event.t}`"
                  :event="event"
                  :t="event.t"
                  :players="people"
                  :teams="teams"
                  :events="events"
                  :corrected="aboutAction(event).length > 0"
                  :saving="saving"
                  @save="saveFor(event, $event)"
                  @cancel="editing = null"
                  @undo="saveFor(event, [])"
                />
              </template>
            </ActionsList>
            <CorrectionsList
              v-if="pane === 'corrections' && fix"
              :corrections="fix.corrections"
              :teams="teams"
              :busy="saving || fixRunning"
              :fill="sideways"
              @seek="fromList"
              @remove="takeBack"
            />
          </div>
          <PendingBar
            v-if="canFix"
            :count="fix?.pending || 0"
            :seconds="fix?.seconds"
            :running="fixRunning"
            :progress="fixProgress"
            :error="fixError"
            :done="fixDone"
            @apply="recompute"
          />
        </template>

        <template #below>
          <section class="panel share">
            <header>
              <div class="stack">
                <h3>{{ t('football.video.clip') }}</h3>
                <small>{{ t('football.video.clipHelp', { time: clock(matchTime) }) }}</small>
              </div>
            </header>
            <div class="row">
              <select v-if="several" v-model="clipCamera" class="pick" :aria-label="t('football.video.clipCamera')">
                <option v-for="id in ids" :key="id" :value="id">{{ id }}</option>
              </select>
              <select v-model="clip" class="pick">
                <option :value="15">15 s</option>
                <option :value="30">30 s</option>
                <option :value="60">1 min</option>
                <option :value="0">{{ t('football.video.toTheEnd') }}</option>
              </select>
              <select
                v-model="videoLang"
                class="pick"
                :aria-label="t('football.videoLang')"
                :title="t('football.videoLangHint')"
              >
                <option value="fr">Français</option>
                <option value="en">English</option>
              </select>
              <button class="btn primary make" :disabled="running" @click="exportClip">
                {{ running ? t('football.video.making') : t('football.video.make') }}
              </button>
            </div>
            <div v-if="running && job" class="spread">
              <div class="progress thin grow"><div :style="{ width: Math.max(3, 100 * progress) + '%' }"></div></div>
              <small>{{ duration(job.duration_s) }}</small>
              <button class="btn danger sm" @click="cancelClip">■ {{ t('football.analysis.stop') }}</button>
            </div>
            <p v-if="job?.state === 'cancelled'" class="muted">{{ t('football.video.stopped') }}</p>
            <p v-if="job?.state === 'done'" class="muted">
              {{ t('football.video.made', { time: duration(job.duration_s) }) }}
            </p>
            <div v-if="job?.state === 'done' && job.result" class="row">
              <a class="btn" :href="job.result + '?download=1'">⬇ {{ t('football.export.download') }}</a>
              <button class="btn" @click="share">↗ {{ t('football.export.share') }}</button>
              <video :src="job.result" controls playsinline class="clip"></video>
            </div>
            <p v-if="job?.state === 'failed'" class="error-box">{{ job.error }}</p>
          </section>
        </template>
      </ReviewLayout>
    </template>
    <p v-else-if="!error" class="muted">{{ t('football.loading') }}</p>
  </div>
</template>

<style scoped>
/* the column beside the video: its head, the list (which takes the room left on a wide screen), then what waits
   to be computed */
.side-head {
  display: grid;
  gap: 6px;
}
.side-head .n {
  opacity: 0.7;
  font-weight: 500;
}
.side-body {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-height: 0;
  min-width: 0;
}
.side-body > :last-child {
  flex: 1;
  min-height: 0;
}
.adding {
  padding: 10px;
  border: 1px solid var(--accent);
  border-radius: var(--radius);
  background: var(--bg-2);
}
/* a video alone, with its options under it, fits in the window whatever its shape (4:3 or 16:9) */
.stage.sideways:not(.several) .player {
  width: 100%;
  justify-self: center;
  max-width: calc(max(240px, 100vh - var(--bar) - 72px) * var(--aspect));
}
.stage.sideways.several {
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr));
}
.stage {
  display: grid;
  gap: 8px;
  scroll-margin-top: 60px;
}
.stage.several {
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
}
.player {
  position: relative;
  background: #000;
  border-radius: var(--radius);
  overflow: hidden;
}
.player video {
  width: 100%;
  display: block;
}
.minimap {
  position: absolute;
  right: 1.5%;
  bottom: 13%;
  pointer-events: none;
}
.cam-name {
  position: absolute;
  left: 8px;
  top: 8px;
  background: rgba(10, 18, 26, 0.85);
  color: var(--text);
  font-size: 12px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 99px;
}
.controls {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.controls .seek {
  flex: 1;
  min-width: 140px;
}
.controls .time {
  font-variant-numeric: tabular-nums;
  color: var(--muted);
  font-size: 14px;
}
.options {
  gap: 16px;
}
.range {
  width: 120px;
}
.pick {
  width: auto;
}
.make {
  min-width: 170px;
}
.clip {
  width: 100%;
  max-width: 420px;
  border-radius: var(--radius);
}
.grow {
  flex: 1;
  min-width: 120px;
}
</style>
