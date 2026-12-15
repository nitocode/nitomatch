<script setup lang="ts">
// A rally of a volleyball match replayed in 3D (the world of lib/replay3d.ts on a volleyball court): the players
// with their postures in their team's colour, the ball and its path, each touch marked where it was made. Turn
// around the scene, take the camera's view or a TV, side or top one, play, slow down, go frame by frame; capture
// the picture, draw on it (AnnotateLayer), record the sequence as a video.
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import AnnotateLayer from '../../components/AnnotateLayer.vue'
import { SRC, type ReplayPlayer, type V3 } from '../../lib/replay'
import { ReplayWorld, type Venue, type ViewKey, type WorldScene } from '../../lib/replay3d'
import type { Replay, Team, TeamSaid, Touch } from '../lib/api'
import { kmh, playerLabel, teamColour, teamName } from '../lib/format'

const props = defineProps<{
  replay: Replay
  teams: Record<Team, TeamSaid>
  /** the camera that filmed the rally, when its view of the court was marked */
  camera?: { position: number[]; fov_deg: number } | null
  /** width / height of the video (the camera's angle is the picture's width) */
  aspect?: number
  /** the rally's touches as the results have them (their speed) */
  touches?: Touch[]
}>()
const { t, te } = useI18n()

// ---- the rally as the 3D world takes it --------------------------------------------------------------------
type Frame = (number | null)[] | null
/** 17 x [x, y, z] as 51 numbers; a frame without its hips is not a skeleton (everything hangs on them) */
function flat(frame: number[][] | null | undefined): Frame {
  if (!frame || frame.length < 17) return null
  const out: (number | null)[] = new Array(51).fill(null)
  for (let k = 0; k < 17; k++) {
    const j = frame[k]
    if (!j || j.length < 3 || !j.every((v) => Number.isFinite(v))) continue
    out[k * 3] = j[0]
    out[k * 3 + 1] = j[1]
    out[k * 3 + 2] = j[2]
  }
  return out[33] == null || out[36] == null ? null : out
}
/** where a player stands: between the ankles, else under the hips */
function ground(j: Frame): [number, number] | null {
  if (!j) return null
  const mid = (a: number, b: number): [number, number] | null => {
    const [ax, ay, bx, by] = [j[a * 3], j[a * 3 + 1], j[b * 3], j[b * 3 + 1]]
    return ax == null || ay == null || bx == null || by == null ? null : [(ax + bx) / 2, (ay + by) / 2]
  }
  return mid(15, 16) ?? mid(11, 12)
}
/** short gaps (a player hidden for less than a second) are walked through in a straight line */
function bridge(pos: ([number, number] | null)[], most: number) {
  let last = -1
  for (let i = 0; i < pos.length; i++) {
    const here = pos[i]
    if (!here) continue
    const before = last >= 0 ? pos[last] : null
    if (before && i - last > 1 && i - last <= most)
      for (let k = last + 1; k < i; k++) {
        const u = (k - last) / (i - last)
        pos[k] = [before[0] + (here[0] - before[0]) * u, before[1] + (here[1] - before[1]) * u]
      }
    last = i
  }
  return pos
}
const pids = computed(() => new Map(props.replay.players.map((p, k) => [p.id, k + 1])))
const venue = computed<Venue>(() => ({
  sport: 'volleyball',
  width: props.replay.court.width,
  length: props.replay.court.length,
  netHeight: props.replay.court.net_height,
  attackLine: props.replay.court.attack_line,
  beach: props.replay.court.kind === 'beach',
}))
const speedOf = (time: number) => (props.touches || []).find((x) => Math.abs(x.t - time) <= 0.06)?.speed_kmh ?? null
function sceneOf(): WorldScene {
  const r = props.replay
  const n = r.t.length
  const fps = r.fps || 30
  const players: ReplayPlayer[] = r.players.map((p, k) => {
    const joints = Array.from({ length: n }, (_, i) => flat(p.joints[i]))
    return {
      pid: k + 1,
      name: playerLabel(p),
      side: p.team === 'A' ? 0 : 1,
      color: p.color || teamColour(props.teams, p.team),
      pos: bridge(joints.map(ground), Math.round(fps)),
      joints,
    }
  })
  const ball = Array.from({ length: n }, (_, i): V3 | null => r.ball[i] ?? null)
  // the camera's view: where the camera stood, looking at the middle of the court; its angle is the picture's
  // width, three.js wants the height's
  let camera: WorldScene['camera'] = null
  const c = props.camera
  if (c && c.position?.length >= 3 && c.fov_deg > 0) {
    const half = Math.tan((c.fov_deg * Math.PI) / 360) / (props.aspect || 16 / 9)
    camera = {
      position: [c.position[0], c.position[1], c.position[2]],
      target: [r.court.width / 2, r.court.length / 2, 1],
      fov: Math.min(100, Math.max(15, (Math.atan(half) * 360) / Math.PI)),
    }
  }
  return {
    fps,
    t0: r.t[0] ?? r.start_s,
    n,
    camera,
    players,
    shuttle: ball,
    shuttle_src: ball.map((b) => (b ? SRC.fit : SRC.none)),
    hits: r.touches.map((x) => ({
      t: x.t,
      pid: (x.player && pids.value.get(x.player)) || 0,
      shot: x.kind,
      speed_kmh: speedOf(x.t),
      inferred: false,
      at: [x.x, x.y, x.z] as V3,
    })),
    rallies: [
      {
        landing: r.rally.landing ? [r.rally.landing.x, r.rally.landing.y] : null,
        landing_in: r.rally.landing ? r.rally.landing.in : null,
        landing_t: r.rally.end_t,
        end_t: r.rally.end_t,
        reason: r.rally.reason,
      },
    ],
  }
}
// built when a rally is loaded, not each time the page hears of the match again
const scene = shallowRef<WorldScene>(sceneOf())

// ---- the player ---------------------------------------------------------------------------------------------
const stage = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
const world = shallowRef<ReplayWorld | null>(null)
const time = ref(0)
const playing = ref(true)
const speed = ref(0.5)
const view = ref<ViewKey>('tvA')
const toggles = reactive({ names: true, path: false, trails: true, height: true, touches: true })
const TOGGLES = ['names', 'path', 'trails', 'height', 'touches'] as const
const fullscreen = ref(false)
const webglError = ref(false)
const help = ref(false)
const CONTROLS = ['rotate', 'zoom', 'pan', 'touch', 'views', 'play', 'step', 'helpKey'] as const
const VIEWS: ViewKey[] = ['video', 'tvA', 'tvB', 'side', 'top']
const drawing = ref(false)
const annot = ref<InstanceType<typeof AnnotateLayer>>()
const rec = reactive({ on: false, progress: 0, failed: false })
const REC_TYPES = ['video/mp4;codecs=avc1.42E01E', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
const canRecord =
  typeof MediaRecorder !== 'undefined' &&
  typeof HTMLCanvasElement !== 'undefined' &&
  'captureStream' in HTMLCanvasElement.prototype
let recorder: MediaRecorder | null = null
let recCanvas: HTMLCanvasElement | null = null
let recEnd = 0
/** false: the recording is dropped (another rally is loaded, the page is left) */
let recKeep = true
let raf = 0
let last = 0
let ro: ResizeObserver | null = null

const duration = computed(() => Math.max(0, (scene.value.n - 1) / scene.value.fps))
const videoTime = computed(() => scene.value.t0 + time.value)
const kindName = (kind: string) => (te(`volleyball.touch.${kind}`) ? t(`volleyball.touch.${kind}`) : kind)
const nameOf = (id: string | null) => {
  const p = id ? props.replay.players.find((x) => x.id === id) : null
  return p ? playerLabel(p) : ''
}
const colourOf = (x: { player: string | null; team: Team | null }) =>
  props.replay.players.find((p) => p.id === x.player)?.color || teamColour(props.teams, x.team)
/** the score: before the rally's last ball, then after */
const score = computed(() => {
  const after = props.replay.rally.score_after
  if (!after) return null
  if (videoTime.value >= props.replay.rally.end_t) return after
  const winner = props.replay.rally.winner
  return winner ? { ...after, [winner]: Math.max(0, after[winner] - 1) } : after
})
const lastTouch = computed(() => {
  let found = null
  for (const x of props.replay.touches) if (x.t <= videoTime.value + 0.01) found = x
  return found && videoTime.value - found.t < 2.5 ? found : null
})
const ended = computed(() => videoTime.value >= props.replay.rally.end_t)
const ticks = computed(() =>
  props.replay.touches
    .map((x) => ({
      left: ((x.t - scene.value.t0) / Math.max(0.01, duration.value)) * 100,
      color: colourOf(x),
      title: [kindName(x.kind), nameOf(x.player)].filter(Boolean).join(' · '),
    }))
    .filter((x) => x.left >= 0 && x.left <= 100),
)

function fmt(s: number) {
  const m = Math.floor(s / 60)
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`
}

function tick(now: number) {
  raf = requestAnimationFrame(tick)
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0
  last = now
  const w = world.value
  if (!w) return
  if (playing.value) {
    time.value += dt * speed.value
    if (time.value >= duration.value) {
      time.value = duration.value
      playing.value = false
    }
  }
  Object.assign(w.toggles, toggles)
  w.update(time.value)
  w.render()
  if (rec.on && recCanvas) {
    w.compose(recCanvas, captionLines(), undefined, true)
    rec.progress = duration.value > 0 ? time.value / duration.value : 1
    // the end (or a pause): the last picture is held half a second, then the file is made
    if (playing.value) recEnd = 0
    else if (!recEnd) recEnd = now + 500
    else if (now >= recEnd) stopRecording()
  }
}

function resize() {
  const el = stage.value
  if (!el || !world.value) return
  world.value.setSize(el.clientWidth, el.clientHeight)
}

function load() {
  const w = world.value
  if (!w) return
  stopRecording(false)
  setDrawing(false)
  w.load(scene.value)
  time.value = 0
  playing.value = true
  setView(scene.value.camera ? 'video' : 'tvA', false)
}

onMounted(() => {
  try {
    world.value = new ReplayWorld(canvas.value!, { shot: kindName, speed: 'km/h' }, venue.value)
  } catch {
    webglError.value = true
    return
  }
  ro = new ResizeObserver(resize)
  ro.observe(stage.value!)
  resize()
  load()
  raf = requestAnimationFrame(tick)
  document.addEventListener('fullscreenchange', onFs)
})
onBeforeUnmount(() => {
  stopRecording(false)
  cancelAnimationFrame(raf)
  ro?.disconnect()
  document.removeEventListener('fullscreenchange', onFs)
  world.value?.dispose()
})
// another rally of the match: the same hall, other players' moves
watch(
  () => props.replay,
  () => {
    scene.value = sceneOf()
    load()
  },
)

function setView(k: ViewKey, animate = true) {
  view.value = k
  world.value?.setView(k, animate)
}
function step(frames: number) {
  playing.value = false
  time.value = Math.min(duration.value, Math.max(0, time.value + frames / scene.value.fps))
}
function togglePlay() {
  if (!playing.value && time.value >= duration.value - 1e-3) time.value = 0
  playing.value = !playing.value
}
function onFs() {
  fullscreen.value = document.fullscreenElement === stage.value?.parentElement
  setTimeout(resize, 50)
}
function toggleFullscreen() {
  const el = stage.value?.parentElement
  if (!el) return
  if (document.fullscreenElement) document.exitFullscreen()
  else el.requestFullscreen?.()
}
function onKey(e: KeyboardEvent) {
  const target = e.target as HTMLElement | null
  if (target?.tagName === 'INPUT' && (target as HTMLInputElement).type === 'text') return
  if (target?.tagName === 'SELECT') return
  if (e.key === '?') help.value = !help.value
  else if (e.key === 'Escape') help.value = false
  else if (drawing.value)
    return // the picture is frozen under the drawing
  else if (e.key === ' ') {
    e.preventDefault()
    togglePlay()
  } else if (e.key === 'ArrowRight') step(1)
  else if (e.key === 'ArrowLeft') step(-1)
}

/** what the caption bar of a capture or of a video says */
function captionLines(): string[] {
  const lines = [t('volleyball.replay.rally', { n: props.replay.rally.id })]
  if (score.value)
    lines.push(`${teamName(props.teams, 'A')} ${score.value.A}-${score.value.B} ${teamName(props.teams, 'B')}`)
  lines.push(fmt(videoTime.value))
  const x = lastTouch.value
  if (x) lines.push([kindName(x.kind), nameOf(x.player)].filter(Boolean).join(' · '))
  return lines
}
function save(blob: Blob, name: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
const fileBase = () => `nitomatch-volleyball-rally${props.replay.rally.id}`

async function capture() {
  const w = world.value
  if (!w) return
  const paint = drawing.value
    ? (x: CanvasRenderingContext2D, cw: number, ch: number) => annot.value?.paint(x, cw, ch)
    : undefined
  const blob = await w.snapshot(captionLines(), paint)
  if (blob)
    save(blob, `${fileBase()}-${videoTime.value.toFixed(1).replace('.', 's')}${drawing.value ? '-schema' : ''}.png`)
}

// ---- drawing on the picture ---------------------------------------------------------------------------------
function setDrawing(on: boolean) {
  if (on && rec.on) return
  drawing.value = on
  if (on) {
    playing.value = false
    help.value = false
  }
  if (world.value) world.value.controls.enabled = !on
}

// ---- a video of the rally -----------------------------------------------------------------------------------
/** Plays the rally from its start at the chosen speed and records what is shown, caption bar included. */
function startRecording() {
  const w = world.value
  if (!w || rec.on || !canRecord) return
  setDrawing(false)
  rec.failed = false
  const type = REC_TYPES.find((m) => MediaRecorder.isTypeSupported(m))
  const c = document.createElement('canvas')
  w.compose(c, captionLines())
  const stream = c.captureStream(30)
  const chunks: Blob[] = []
  let r: MediaRecorder
  try {
    r = new MediaRecorder(stream, { ...(type ? { mimeType: type } : {}), videoBitsPerSecond: 8_000_000 })
  } catch {
    rec.failed = true
    return
  }
  r.ondataavailable = (e) => {
    if (e.data.size) chunks.push(e.data)
  }
  r.onstop = () => {
    stream.getTracks().forEach((track) => track.stop())
    const kind = r.mimeType || type || 'video/webm'
    const blob = new Blob(chunks, { type: kind })
    if (!recKeep) recKeep = true
    else if (blob.size) save(blob, `${fileBase()}.${kind.includes('mp4') ? 'mp4' : 'webm'}`)
    else rec.failed = true
    if (recorder === r) recorder = null
    recCanvas = null
    rec.on = false
  }
  recorder = r
  recCanvas = c
  recEnd = 0
  time.value = 0
  playing.value = true
  rec.progress = 0
  rec.on = true
  r.start(500)
}
function stopRecording(keep = true) {
  if (!recorder || recorder.state === 'inactive') return
  recKeep = keep
  recorder.stop()
}
</script>

<template>
  <div class="r3d" :class="{ fs: fullscreen }" tabindex="0" @keydown="onKey">
    <div ref="stage" class="stage">
      <canvas ref="canvas" :aria-label="t('volleyball.replay.canvas')" />
      <AnnotateLayer v-if="drawing" ref="annot" @close="setDrawing(false)" @download="capture" />
      <div v-if="webglError" class="error-box overlay-error">{{ t('replay.noWebgl') }}</div>
      <div class="info">
        <div class="kicker">{{ t('volleyball.replay.rally', { n: replay.rally.id }) }}</div>
        <div v-if="score" class="score">
          <span :style="{ color: teamColour(teams, 'A') }">{{ teamName(teams, 'A') }} {{ score.A }}</span>
          <span class="muted">-</span>
          <span :style="{ color: teamColour(teams, 'B') }">{{ score.B }} {{ teamName(teams, 'B') }}</span>
        </div>
        <div v-if="lastTouch" class="shot">
          <i :style="{ background: colourOf(lastTouch) }" />{{ kindName(lastTouch.kind) }}
          <template v-if="nameOf(lastTouch.player)"> · {{ nameOf(lastTouch.player) }}</template>
          <b v-if="speedOf(lastTouch.t)">{{ kmh(speedOf(lastTouch.t)) }}</b>
        </div>
        <div v-if="ended && replay.rally.winner" class="headline">
          {{
            t('volleyball.replay.pointFor', {
              team: teamName(teams, replay.rally.winner),
              reason: t(`volleyball.reason.${replay.rally.reason}`),
            })
          }}
        </div>
      </div>
      <div v-if="!drawing" class="views" role="group" :aria-label="t('replay.views')">
        <button
          v-for="k in VIEWS"
          :key="k"
          :class="{ on: view === k }"
          :disabled="k === 'video' && !scene.camera"
          @click="setView(k)"
        >
          {{ k === 'tvA' || k === 'tvB' ? t(`volleyball.replay.view.${k}`) : t(`replay.view.${k}`) }}
        </button>
      </div>
      <button
        v-if="!drawing"
        class="help-btn"
        :class="{ on: help }"
        :title="t('replay.controls.title')"
        :aria-label="t('replay.controls.title')"
        :aria-expanded="help"
        @click="help = !help"
      >
        ?
      </button>
      <div v-if="help" class="help" role="dialog" :aria-label="t('replay.controls.title')">
        <div class="help-head">
          <b>{{ t('replay.controls.title') }}</b>
          <button :aria-label="t('replay.controls.close')" :title="t('replay.controls.close')" @click="help = false">
            ×
          </button>
        </div>
        <dl>
          <template v-for="k in CONTROLS" :key="k">
            <dt>{{ t(`replay.controls.${k}.key`) }}</dt>
            <dd>{{ t(`replay.controls.${k}.what`) }}</dd>
          </template>
        </dl>
      </div>
      <div v-if="rec.on" class="rec small" role="status">
        <i />{{ t('replay.record.on') }} {{ Math.round(rec.progress * 100) }} %
      </div>
    </div>

    <div class="bar">
      <button
        class="btn sm icon"
        :disabled="drawing"
        :aria-label="playing ? t('demo.pause') : t('demo.play')"
        @click="togglePlay"
      >
        <svg v-if="playing" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
          <path d="M7 5h4v14H7zm6 0h4v14h-4z" fill="currentColor" />
        </svg>
        <svg v-else viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
          <path d="M8 5v14l11-7z" fill="currentColor" />
        </svg>
      </button>
      <button
        class="btn sm ghost icon"
        :disabled="drawing"
        :title="t('replay.prevFrame')"
        :aria-label="t('replay.prevFrame')"
        @click="step(-1)"
      >
        ‹
      </button>
      <button
        class="btn sm ghost icon"
        :disabled="drawing"
        :title="t('replay.nextFrame')"
        :aria-label="t('replay.nextFrame')"
        @click="step(1)"
      >
        ›
      </button>
      <div class="timeline">
        <input
          v-model.number="time"
          type="range"
          min="0"
          :max="duration"
          :step="1 / scene.fps"
          :disabled="drawing"
          :aria-label="t('demo.seek')"
          @input="playing = false"
        />
        <span
          v-for="(k, i) in ticks"
          :key="i"
          class="tick"
          :style="{ left: `${k.left}%`, background: k.color }"
          :title="k.title"
        />
      </div>
      <span class="small time">{{ fmt(videoTime) }}</span>
      <select v-model.number="speed" class="speed" :aria-label="t('replay.speed')">
        <option :value="0.1">×0.1</option>
        <option :value="0.25">×0.25</option>
        <option :value="0.5">×0.5</option>
        <option :value="1">×1</option>
      </select>
      <button class="btn sm primary" :title="t('volleyball.replay.captureHint')" @click="capture">
        📷 {{ t('replay.capture') }}
      </button>
      <button
        class="btn sm"
        :class="{ active: drawing }"
        :disabled="rec.on"
        :title="t('replay.draw.openHint')"
        @click="setDrawing(!drawing)"
      >
        ✏️ {{ t('replay.draw.open') }}
      </button>
      <button
        v-if="canRecord"
        class="btn sm"
        :class="{ active: rec.on }"
        :title="t('replay.record.hint')"
        @click="rec.on ? stopRecording() : startRecording()"
      >
        <template v-if="rec.on">■ {{ t('replay.record.stop') }}</template>
        <template v-else>⏺ {{ t('replay.record.start') }}</template>
      </button>
      <button class="btn sm ghost" :title="t('replay.fullscreen')" @click="toggleFullscreen">⛶</button>
    </div>
    <p v-if="rec.failed" class="small error-box">{{ t('replay.record.failed') }}</p>
    <div class="toggles">
      <label v-for="k in TOGGLES" :key="k" class="check small">
        <input v-model="toggles[k]" type="checkbox" />{{ t(`volleyball.replay.toggle.${k}`) }}
      </label>
    </div>
  </div>
</template>

<style scoped>
.r3d {
  display: flex;
  flex-direction: column;
  gap: 8px;
  outline: none;
}
.r3d.fs {
  background: var(--bg);
  padding: 10px;
}
.stage {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: var(--radius);
  overflow: hidden;
  background: #0c141c;
}
.r3d.fs .stage {
  aspect-ratio: auto;
  flex: 1;
}
canvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: grab;
}
canvas:active {
  cursor: grabbing;
}
.info {
  position: absolute;
  top: 10px;
  left: 10px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 8px 12px;
  border-radius: var(--radius);
  background: rgba(8, 14, 20, 0.72);
  pointer-events: none;
  max-width: min(60%, 420px);
}
.score {
  font-size: 20px;
  font-weight: 700;
  display: flex;
  gap: 8px;
}
.shot {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 14px;
  font-weight: 600;
}
.shot i {
  width: 10px;
  height: 10px;
  border-radius: 50%;
}
.shot b {
  color: var(--muted);
}
.headline {
  font-size: 13px;
  color: #c4d2df;
}
.views {
  position: absolute;
  top: 10px;
  right: 10px;
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 4px;
  max-width: 50%;
}
.views button {
  border: 1px solid var(--line);
  background: rgba(8, 14, 20, 0.75);
  color: var(--muted);
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  padding: 4px 9px;
  border-radius: 99px;
  cursor: pointer;
}
.views button.on {
  background: var(--accent);
  border-color: var(--accent);
  color: #04121c;
}
.views button:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.help-btn {
  position: absolute;
  left: 10px;
  bottom: 10px;
  width: 30px;
  height: 30px;
  border-radius: 50%;
  border: 1px solid var(--line);
  background: rgba(8, 14, 20, 0.8);
  color: var(--text);
  font: 700 16px/1 inherit;
  cursor: pointer;
}
.help-btn:hover,
.help-btn.on {
  border-color: var(--accent);
  color: var(--accent);
}
.help {
  position: absolute;
  left: 10px;
  bottom: 48px;
  z-index: 2;
  width: min(420px, calc(100% - 20px));
  padding: 12px 14px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: rgba(8, 14, 20, 0.94);
}
.help-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.help-head button {
  border: 0;
  background: none;
  color: var(--muted);
  font-size: 20px;
  line-height: 1;
  cursor: pointer;
}
.help dl {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 5px 14px;
  margin: 0;
  font-size: 13.5px;
}
.help dt {
  font-weight: 700;
  color: var(--accent);
  white-space: nowrap;
}
.help dd {
  margin: 0;
  color: var(--text);
}
.rec {
  position: absolute;
  top: 10px;
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 3px 10px;
  border-radius: 99px;
  background: rgba(8, 14, 20, 0.85);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  pointer-events: none;
}
.rec i {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #ff5a5f;
  animation: blink 1s steps(2, start) infinite;
}
@keyframes blink {
  to {
    visibility: hidden;
  }
}
.btn.active {
  border-color: var(--accent);
  color: var(--accent);
}
.overlay-error {
  position: absolute;
  inset: 20% 10%;
  height: fit-content;
}
.bar {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.icon {
  width: 34px;
  padding: 0;
  font-size: 18px;
}
.timeline {
  position: relative;
  flex: 1;
  min-width: 160px;
  display: flex;
  align-items: center;
}
.timeline input {
  width: 100%;
}
.tick {
  position: absolute;
  top: -4px;
  width: 3px;
  height: 8px;
  border-radius: 2px;
  transform: translateX(-1px);
  pointer-events: auto;
}
.time {
  font-variant-numeric: tabular-nums;
  min-width: 52px;
}
.speed {
  width: auto;
  min-height: 30px;
}
.toggles {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 16px;
}
@media (max-width: 640px) {
  .views {
    max-width: 100%;
    top: auto;
    bottom: 30px;
    right: 6px;
  }
  .info {
    max-width: 75%;
  }
  .help dl {
    grid-template-columns: 1fr;
    gap: 1px 0;
  }
  .help dd {
    margin-bottom: 5px;
  }
}
</style>
