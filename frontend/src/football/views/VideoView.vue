<script setup lang="ts">
// The videos of the match with the pitch seen from above drawn live in their corner (players, names, ball,
// actions): one camera, or all of them side by side and in step (the first one leads, the others follow it with
// their time offset); the list of actions to jump to, on the right of the video on a wide screen (from one action
// to the next without scrolling), under it on a phone; a clip of one camera exported as a video to share.
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import ActionsList from '../components/ActionsList.vue'
import { api, followJob, isRunning, type Job, type Positions } from '../lib/api'
import { shareOrDownload } from '../../lib/exporting'
import { clock, duration } from '../lib/format'
import { actionsAt, at, placeAt, shortLabels, topView, type Dot } from '../lib/pitch'

/** arg: a match second to start at */
const props = defineProps<{ match: string; arg?: string }>()
const { t } = useI18n()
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
const clipCamera = ref('')
const job = ref<Job | null>(null)
/** the leading video's own time (currentTime itself is not reactive) */
const now = ref(0)
const length = ref(0)
const playing = ref(false)
const rate = ref(1)
const stage = ref<HTMLElement | null>(null)
const layout = ref<HTMLElement | null>(null)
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
const startAt = () => (props.arg != null && props.arg !== '' && !Number.isNaN(Number(props.arg)) ? Number(props.arg) : null)
onMounted(async () => {
  try {
    data.value = await api.positions(props.match)
    const all = Object.keys(data.value.cameras)
    const kept = remembered()
    camera.value = kept === 'all' && all.length > 1 ? 'all' : kept && all.includes(kept) ? kept : all.length > 1 ? 'all' : all[0]
    clipCamera.value = all[0]
    draw()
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

// A wide screen: the actions in a column on the right of the video. The column goes from where it starts in the
// window (under what the page has above the video, then under the top bar once that has scrolled away) down to
// the bottom of the window, and a video alone is never taller than the window: both are in sight together.
/** px: the top bar of the app stays on top of the page */
const BAR = 60
const screen = window.matchMedia('(min-width: 1000px)')
const wide = ref(screen.matches)
const sideways = computed(() => wide.value && events.value.length > 0)
const top = ref(BAR)
const onScreen = (e: MediaQueryListEvent) => {
  wide.value = e.matches
}
// looked at again on each scroll, and four times a second with the videos' state (see `ticking`): what is above
// the video changes height without a scroll (the match's header loads, a notice shows)
const place = () => {
  if (layout.value) top.value = Math.max(BAR, Math.round(layout.value.getBoundingClientRect().top))
}
onMounted(() => {
  screen.addEventListener('change', onScreen)
  window.addEventListener('scroll', place, { passive: true })
  window.addEventListener('resize', place)
})
onUnmounted(() => {
  screen.removeEventListener('change', onScreen)
  window.removeEventListener('scroll', place)
  window.removeEventListener('resize', place)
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
      if (box && (box.top < BAR - 12 || box.bottom > window.innerHeight)) stage.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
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
    players.push({ x: xy.x, y: xy.y, lost: xy.lost, keeper, label: labels.value[pid], colour: colours[keeper ? `${p.team}-goalkeeper` : (p.team ?? '')] || '#b4b4b4' })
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
const ticking = window.setInterval(() => {
  keep()
  place()
}, 250)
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
    const j = await api.minimap(props.match, { camera: id, start, duration: clip.value || null })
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
      <div ref="layout" class="watch" :class="{ sideways }" :style="{ '--top': top + 'px', '--bar': BAR + 'px' }">
        <div class="main">
          <div class="spread">
            <h2>{{ t('football.tabs.video') }}</h2>
            <div class="seg sm" role="group" :aria-label="t('football.analysis.col.camera')">
              <button v-for="id in ids" :key="id" :class="{ on: camera === id }" @click="camera = id">{{ id }}</button>
              <button v-if="ids.length > 1" :class="{ on: camera === 'all' }" @click="camera = 'all'">{{ t('football.video.allCameras', { n: ids.length }) }}</button>
            </div>
          </div>
          <div ref="stage" class="stage" :class="{ several }">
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
              <canvas v-show="overlay" :ref="(el) => setCanvas(id, el)" class="minimap" :aria-label="t('football.video.topView')"></canvas>
              <span v-if="several" class="cam-name">{{ id }}</span>
            </div>
          </div>
          <div v-if="several" class="controls">
            <button class="btn sm" :aria-label="playing ? t('football.pause') : t('football.play')" @click="toggle">{{ playing ? '❚❚' : '▶' }}</button>
            <button class="btn sm" :aria-label="t('football.tag.back5')" @click="jump(-5)">−5 s</button>
            <button class="btn sm" :aria-label="t('football.tag.forward5')" @click="jump(5)">+5 s</button>
            <input type="range" class="seek" min="0" :max="length || 0" step="0.1" :value="now" :aria-label="t('football.tag.moment')" @input="scrub" />
            <span class="time">{{ clock(matchTime) }} / {{ clock(length + offset(lead)) }}</span>
            <select v-model.number="rate" class="pick" :aria-label="t('football.video.speed')">
              <option :value="0.5">×0.5</option>
              <option :value="1">×1</option>
              <option :value="2">×2</option>
            </select>
          </div>

          <div class="row options">
            <label class="check"><input v-model="overlay" type="checkbox" /> {{ t('football.video.topViewShort') }}</label>
            <label class="check"><input v-model="names" type="checkbox" /> {{ t('football.video.names') }}</label>
            <label class="row">{{ t('football.video.size') }} <input v-model.number="size" type="range" min="0.22" max="0.6" step="0.02" class="range" /></label>
            <label class="row">
              {{ t('football.video.pitch') }}
              <input v-model.number="opacity" type="range" min="0.15" max="0.9" step="0.05" class="range" :aria-label="t('football.video.opacity')" />
            </label>
          </div>
        </div>

        <section v-if="events.length" class="panel side">
          <header>
            <h3>{{ t('football.results.actions') }}</h3>
            <small>{{ t('football.video.clickAction', { s: LEAD_S }) }}<template v-if="!sideways"> · {{ t('football.video.alsoOnPitch') }}</template></small>
          </header>
          <ActionsList :events="events" :teams="teams" :label="labelOf" :now="matchTime" height="300px" :fill="sideways" @seek="fromList" />
        </section>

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
            <button class="btn primary make" :disabled="running" @click="exportClip">{{ running ? t('football.video.making') : t('football.video.make') }}</button>
          </div>
          <div v-if="running && job" class="spread">
            <div class="progress thin grow"><div :style="{ width: Math.max(3, 100 * progress) + '%' }"></div></div>
            <small>{{ duration(job.duration_s) }}</small>
            <button class="btn danger sm" @click="cancelClip">■ {{ t('football.analysis.stop') }}</button>
          </div>
          <p v-if="job?.state === 'cancelled'" class="muted">{{ t('football.video.stopped') }}</p>
          <p v-if="job?.state === 'done'" class="muted">{{ t('football.video.made', { time: duration(job.duration_s) }) }}</p>
          <div v-if="job?.state === 'done' && job.result" class="row">
            <a class="btn" :href="job.result + '?download=1'">⬇ {{ t('football.export.download') }}</a>
            <button class="btn" @click="share">↗ {{ t('football.export.share') }}</button>
            <video :src="job.result" controls playsinline class="clip"></video>
          </div>
          <p v-if="job?.state === 'failed'" class="error-box">{{ job.error }}</p>
        </section>
      </div>
    </template>
    <p v-else-if="!error" class="muted">{{ t('football.loading') }}</p>
  </div>
</template>

<style scoped>
.watch,
.main {
  display: grid;
  gap: 16px;
  min-width: 0;
}
/* a wide screen: the video on the left, the actions in a column on the right that stays in the window */
.watch.sideways {
  grid-template-columns: minmax(0, 1fr) clamp(320px, 27vw, 400px);
  grid-template-areas:
    'main side'
    'share side';
  align-items: start;
}
.watch.sideways .main {
  grid-area: main;
}
.watch.sideways .share {
  grid-area: share;
}
.watch.sideways .side {
  grid-area: side;
  position: sticky;
  top: var(--bar);
  height: calc(100vh - var(--top) - 16px);
  min-height: 300px;
  grid-template-rows: auto minmax(0, 1fr);
}
/* a video alone, with its options under it, fits in the window whatever its shape (4:3 or 16:9) */
.watch.sideways .stage:not(.several) .player {
  width: 100%;
  justify-self: center;
  max-width: calc(max(240px, 100vh - var(--bar) - 72px) * var(--aspect));
}
.watch.sideways .stage.several {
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
