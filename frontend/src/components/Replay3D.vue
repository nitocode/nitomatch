<script setup lang="ts">
/**
 * Interactive 3D replay of a moment (three.js, lib/replay3d.ts): orbit the camera, jump
 * to the original camera or TV / side / top views, scrub frame by frame, take captures,
 * draw a diagram on the frozen picture (AnnotateLayer) and record the sequence as a video.
 */
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import AnnotateLayer from './AnnotateLayer.vue'
import type { ReplayScene } from '../lib/replay'
import { ReplayWorld, TENNIS, type ViewKey } from '../lib/replay3d'

/** compact: showcase (landing page) without controls, looping, slowly turning */
const props = defineProps<{ scene: ReplayScene; compact?: boolean }>()
const { t, te, locale } = useI18n()

const stage = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
const world = shallowRef<ReplayWorld | null>(null)
const time = ref(0)
const playing = ref(true)
const speed = ref(0.5)
const view = ref<ViewKey>('video')
const toggles = reactive({ names: true, path: false, trails: true, height: true })
const fullscreen = ref(false)
const webglError = ref(false)
/** camera controls explained (the "?" button) */
const help = ref(false)
const CONTROLS = ['rotate', 'zoom', 'pan', 'touch', 'views', 'play', 'step', 'helpKey'] as const
/** drawing on the frozen picture */
const drawing = ref(false)
const annot = ref<InstanceType<typeof AnnotateLayer>>()
/** recording the sequence as a video */
const rec = reactive({ on: false, progress: 0, failed: false })
const REC_TYPES = ['video/mp4;codecs=avc1.42E01E', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
const canRecord =
  typeof MediaRecorder !== 'undefined' &&
  typeof HTMLCanvasElement !== 'undefined' &&
  'captureStream' in HTMLCanvasElement.prototype
let recorder: MediaRecorder | null = null
let recCanvas: HTMLCanvasElement | null = null
let recEnd = 0
/** false: the recording is dropped (another moment is loaded, the page is left) */
let recKeep = true
let raf = 0
let last = 0
let ro: ResizeObserver | null = null

const duration = computed(() => (props.scene.n - 1) / props.scene.fps)
const videoTime = computed(() => props.scene.t0 + time.value)
/** a sport with words of its own: tennis has them under tennis.replay3d */
const tennis = props.scene.sport === 'tennis'
const words = (key: string) => (tennis ? `tennis.replay3d.${key}` : `replay.${key}`)
const shotKey = (s: string) => (tennis ? `tennis.kinds.${s}` : `shot.${s}`)
const shotName = (s: string) => (te(shotKey(s)) ? t(shotKey(s)) : s)
const VIEWS: ViewKey[] = ['video', 'tvA', 'tvB', 'side', 'top']

/** rally on screen and its score: before the landing, then after */
const rally = computed(() => {
  const vt = videoTime.value
  return props.scene.rallies.find((r) => vt >= r.start_t - 1.2 && vt <= r.end_t + 2) ?? props.scene.rallies[0] ?? null
})
const over = computed(() => !!rally.value && videoTime.value >= (rally.value.landing_t ?? rally.value.end_t))
const score = computed(() => {
  const r = rally.value
  if (!r) return null
  return over.value ? r.score_after : r.score_before
})
const sets = computed(() => (over.value ? rally.value?.sets_after : rally.value?.sets_before) ?? '')
const lastHit = computed(() => {
  let h = null
  for (const x of props.scene.hits) if (x.t <= videoTime.value + 0.01 && x.shot !== 'unknown') h = x
  return h && videoTime.value - h.t < 2.5 ? h : null
})
const playerName = (pid: number) => props.scene.players.find((p) => p.pid === pid)?.name ?? ''
const playerColor = (pid: number) => props.scene.players.find((p) => p.pid === pid)?.color ?? '#fff'
const teamColor = (side: number) => props.scene.players.find((p) => p.side === side)?.color ?? '#fff'
const headline = computed(() => {
  const r = rally.value
  if (!r?.headline || videoTime.value < (r.landing_t ?? r.end_t)) return ''
  return r.headline[locale.value as 'fr' | 'en'] ?? r.headline.en
})
const ticks = computed(() =>
  props.scene.hits
    .filter((h) => h.shot !== 'unknown')
    .map((h) => ({
      left: ((h.t - props.scene.t0) / Math.max(0.01, duration.value)) * 100,
      color: playerColor(h.pid),
      title: `${shotName(h.shot)} · ${playerName(h.pid)}`,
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
      if (props.compact) time.value = 0
      else {
        time.value = duration.value
        playing.value = false
      }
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
  w.load(props.scene)
  time.value = 0
  playing.value = true
  if (props.compact) {
    speed.value = 0.6
    toggles.path = false
    setView('tvA', false)
    w.controls.autoRotate = true
    w.controls.autoRotateSpeed = 0.5
    w.controls.enableZoom = false
  } else setView(props.scene.camera ? 'video' : 'tvA', false)
}

onMounted(() => {
  try {
    world.value = new ReplayWorld(canvas.value!, { shot: shotName, speed: 'km/h' }, tennis ? TENNIS : undefined)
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
watch(() => props.scene, load)

function setView(k: ViewKey, animate = true) {
  view.value = k
  world.value?.setView(k, animate)
}
function step(frames: number) {
  playing.value = false
  time.value = Math.min(duration.value, Math.max(0, time.value + frames / props.scene.fps))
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
  if ((e.target as HTMLElement | null)?.tagName === 'INPUT' && (e.target as HTMLInputElement).type === 'text') return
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
  const r = rally.value
  const lines = []
  if (r) lines.push(`${t('replay.point')} ${r.index + 1}`)
  if (sets.value) lines.push(sets.value)
  if (score.value) lines.push(`${props.scene.teams[0]} ${score.value[0]}-${score.value[1]} ${props.scene.teams[1]}`)
  lines.push(fmt(videoTime.value))
  if (lastHit.value) lines.push(`${shotName(lastHit.value.shot)} · ${playerName(lastHit.value.pid)}`)
  if (props.scene.simulated) lines.push(t('replay.simulated'))
  return lines
}
function save(blob: Blob, name: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
const fileBase = () =>
  `nitomatch-${rally.value ? `point${rally.value.index + 1}` : fmt(props.scene.t0).replace(':', 'm').replace('.', 's')}`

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

// ------------------------------------------------------------- drawing on the picture
function setDrawing(on: boolean) {
  if (on && rec.on) return
  drawing.value = on
  if (on) {
    playing.value = false
    help.value = false
  }
  if (world.value) world.value.controls.enabled = !on
}

// ------------------------------------------------------------- video of the sequence
/** Plays the sequence from its start at the chosen speed and records what is shown,
 *  caption bar included; the camera can be moved meanwhile. */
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
    stream.getTracks().forEach((tr) => tr.stop())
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
  <div class="r3d" :class="{ fs: fullscreen, compact }" tabindex="0" @keydown="onKey">
    <div ref="stage" class="stage">
      <canvas ref="canvas" :aria-label="t('replay.canvas')" />
      <AnnotateLayer v-if="drawing" ref="annot" @close="setDrawing(false)" @download="capture" />
      <div v-if="webglError" class="error-box overlay-error">{{ t('replay.noWebgl') }}</div>
      <div class="info">
        <div v-if="rally" class="kicker">
          {{ t('replay.point') }} {{ rally.index + 1 }}<template v-if="sets"> · {{ sets }}</template>
        </div>
        <div v-if="score" class="score">
          <span :style="{ color: teamColor(0) }">{{ scene.teams[0] }} {{ score[0] }}</span>
          <span class="muted">-</span>
          <span :style="{ color: teamColor(1) }">{{ score[1] }} {{ scene.teams[1] }}</span>
        </div>
        <div v-if="lastHit" class="shot">
          <i :style="{ background: playerColor(lastHit.pid) }" />{{ shotName(lastHit.shot) }} ·
          {{ playerName(lastHit.pid) }}
          <b v-if="lastHit.speed_kmh">{{ Math.round(lastHit.speed_kmh) }} km/h</b>
        </div>
        <div v-if="headline" class="headline">{{ headline }}</div>
      </div>
      <div v-if="!compact && !drawing" class="views" role="group" :aria-label="t('replay.views')">
        <button
          v-for="k in VIEWS"
          :key="k"
          :class="{ on: view === k }"
          :disabled="k === 'video' && !scene.camera"
          @click="setView(k)"
        >
          {{ t(`replay.view.${k}`) }}
        </button>
      </div>
      <button
        v-if="!compact && !drawing"
        class="help-btn"
        :class="{ on: help }"
        :title="t('replay.controls.title')"
        :aria-label="t('replay.controls.title')"
        :aria-expanded="help"
        @click="help = !help"
      >
        ?
      </button>
      <div v-if="help && !compact" class="help" role="dialog" :aria-label="t('replay.controls.title')">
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
      <span v-if="scene.simulated && !compact" class="sim small">{{ t('replay.simulated') }}</span>
    </div>

    <div v-if="!compact" class="bar">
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
      <button class="btn sm primary" :title="t('replay.captureHint')" @click="capture">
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
    <div v-if="!compact" class="toggles">
      <label v-for="k in ['names', 'path', 'trails', 'height'] as const" :key="k" class="check small">
        <input v-model="toggles[k]" type="checkbox" />{{
          t(tennis && k === 'path' ? words('path') : `replay.toggle.${k}`)
        }}
      </label>
    </div>
    <p v-if="!compact" class="small muted quality">
      {{
        t(words('quality'), {
          joints: Math.round(scene.quality.joints_pct),
          fit: Math.round(scene.quality.shuttle_fit_pct),
          est: Math.round(scene.quality.shuttle_est_pct),
        })
      }}
      {{ scene.simulated ? t('replay.qualitySim') : t(words('qualityHow')) }}
    </p>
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
.sim {
  position: absolute;
  right: 10px;
  bottom: 8px;
  padding: 2px 8px;
  border-radius: 4px;
  background: rgba(255, 181, 71, 0.18);
  color: var(--orange);
  font-weight: 600;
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
.quality {
  margin: 0;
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
