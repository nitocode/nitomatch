<script setup lang="ts">
/**
 * A moment of a goalkeeper's video in 3D (lib/replay3d.ts): turn around the goal, jump to the camera of the video,
 * behind the goal, the shooter's eye, the side or above, play it slowly or frame by frame, take a capture, draw a
 * coach's diagram on the frozen picture (the app's AnnotateLayer, as on badminton's replay) and record it as a
 * video. Needs the goal marked on the view of the moment: the server says so otherwise.
 */
import { computed, onBeforeUnmount, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import AnnotateLayer from '../../components/AnnotateLayer.vue'
import { api } from '../lib/api'
import { clock } from '../lib/format'
import { GoalkeeperWorld, type ReplayMoment, type ReplayScene, type ViewKey } from '../lib/replay3d'

const props = defineProps<{ session: string; t0: number; t1: number; title?: string }>()
const emit = defineEmits<{ close: []; markGoal: [] }>()
const { t } = useI18n()

const stage = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
const world = shallowRef<GoalkeeperWorld | null>(null)
const scene = shallowRef<ReplayScene | null>(null)
const error = ref('')
const loading = ref(true)
const time = ref(0)
const playing = ref(true)
const speed = ref(0.5)
const view = ref<ViewKey>('video')
const toggles = reactive({ angle: true, trail: true, labels: true })
const fullscreen = ref(false)
const webglError = ref(false)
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
let recKeep = true
let raf = 0
let last = 0
let ro: ResizeObserver | null = null

const VIEWS: ViewKey[] = ['video', 'behind', 'shooter', 'side', 'top']
const duration = computed(() => scene.value?.duration ?? 0)
const videoTime = computed(() => (scene.value?.t0 ?? props.t0) + time.value)
const name = (m: ReplayMoment) =>
  `${t(`goalkeeper.kind.${m.kind}`)}${m.outcome && m.kind !== 'distribution' ? ` · ${t(`goalkeeper.outcome.${m.outcome}`)}` : ''}`
const current = computed(() => {
  let found: ReplayMoment | null = null
  for (const m of scene.value?.actions ?? []) if (time.value >= (m.strike_t ?? m.t) - 0.3) found = m
  return found && time.value <= found.end_t + 1.5 ? found : null
})
const ticks = computed(() =>
  (scene.value?.actions ?? [])
    .map((m) => ({ left: (m.t / Math.max(0.01, duration.value)) * 100, title: name(m), outcome: m.outcome }))
    .filter((x) => x.left >= 0 && x.left <= 100),
)

function tick(now: number) {
  raf = requestAnimationFrame(tick)
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0
  last = now
  const w = world.value
  if (!w || !scene.value) return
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
    if (playing.value) recEnd = 0
    else if (!recEnd) recEnd = now + 500
    else if (now >= recEnd) stopRecording()
  }
}

function resize() {
  const el = stage.value
  if (el && world.value) world.value.setSize(el.clientWidth, el.clientHeight)
}

async function load() {
  loading.value = true
  error.value = ''
  stopRecording(false)
  setDrawing(false)
  try {
    const found = await api.replay(props.session, props.t0, props.t1)
    scene.value = found
    world.value?.load(found)
    time.value = 0
    playing.value = true
    setView('video', false)
  } catch (e) {
    error.value = (e as Error).message
    scene.value = null
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  try {
    world.value = new GoalkeeperWorld(canvas.value!, name)
  } catch {
    webglError.value = true
    loading.value = false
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
watch(() => [props.t0, props.t1], load)

function setView(k: ViewKey, animate = true) {
  view.value = k
  world.value?.setView(k, animate)
}
function step(frames: number) {
  playing.value = false
  const fps = scene.value?.fps || 25
  time.value = Math.min(duration.value, Math.max(0, time.value + frames / fps))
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
  if (drawing.value) return // the picture is frozen under the drawing
  if (e.key === ' ') {
    e.preventDefault()
    e.stopPropagation()
    togglePlay()
  } else if (e.key === 'ArrowRight') step(1)
  else if (e.key === 'ArrowLeft') step(-1)
}

function captionLines(): string[] {
  const lines = [props.title || t('goalkeeper.replay.title'), clock(videoTime.value)]
  if (current.value) lines.push(name(current.value))
  return lines
}
function save(blob: Blob, file: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = file
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
const fileBase = () => `nitomatch-gardien-${clock(props.t0).replace(':', 'm')}`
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

function setDrawing(on: boolean) {
  if (on && rec.on) return
  drawing.value = on
  if (on) playing.value = false
  if (world.value) world.value.controls.enabled = !on
}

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
  <section class="panel r3d" :class="{ fs: fullscreen }" tabindex="0" @keydown="onKey">
    <header class="spread head">
      <div class="stack tight">
        <h3>{{ t('goalkeeper.replay.title') }}</h3>
        <small class="muted">{{ t('goalkeeper.replay.help') }}</small>
      </div>
      <button class="btn ghost sm" :aria-label="t('goalkeeper.replay.close')" @click="emit('close')">×</button>
    </header>
    <div ref="stage" class="stage">
      <canvas ref="canvas" :aria-label="t('goalkeeper.replay.canvas')" />
      <AnnotateLayer v-if="drawing" ref="annot" @close="setDrawing(false)" @download="capture" />
      <div v-if="webglError" class="overlay error-box">{{ t('goalkeeper.replay.noWebgl') }}</div>
      <div v-else-if="loading" class="overlay muted">{{ t('goalkeeper.replay.loading') }}</div>
      <div v-else-if="error" class="overlay">
        <p class="error-box">{{ error }}</p>
        <button class="btn sm primary" @click="emit('markGoal')">{{ t('goalkeeper.replay.markGoal') }}</button>
      </div>
      <div v-if="current && !drawing" class="info">
        <b>{{ name(current) }}</b>
        <small v-if="current.shooter">{{ t('goalkeeper.replay.angleShown') }}</small>
      </div>
      <div v-if="scene && !drawing" class="views" role="group" :aria-label="t('goalkeeper.replay.views')">
        <button v-for="k in VIEWS" :key="k" :class="{ on: view === k }" @click="setView(k)">
          {{ t(`goalkeeper.replay.view.${k}`) }}
        </button>
      </div>
      <div v-if="rec.on" class="rec small" role="status">
        <i />{{ t('goalkeeper.replay.record.on') }} {{ Math.round(rec.progress * 100) }} %
      </div>
    </div>

    <div v-if="scene" class="bar">
      <button class="btn sm icon" :disabled="drawing" @click="togglePlay">
        <svg v-if="playing" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
          <path d="M7 5h4v14H7zm6 0h4v14h-4z" fill="currentColor" />
        </svg>
        <svg v-else viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
          <path d="M8 5v14l11-7z" fill="currentColor" />
        </svg>
      </button>
      <button class="btn sm ghost icon" :disabled="drawing" :title="t('goalkeeper.replay.prevFrame')" @click="step(-1)">
        ‹
      </button>
      <button class="btn sm ghost icon" :disabled="drawing" :title="t('goalkeeper.replay.nextFrame')" @click="step(1)">
        ›
      </button>
      <div class="timeline">
        <input
          v-model.number="time"
          type="range"
          min="0"
          :max="duration"
          :step="1 / (scene.fps || 25)"
          :disabled="drawing"
          @input="playing = false"
        />
        <span
          v-for="(k, i) in ticks"
          :key="i"
          class="tick"
          :class="k.outcome || ''"
          :style="{ left: `${k.left}%` }"
          :title="k.title"
        />
      </div>
      <span class="small time">{{ clock(videoTime) }}</span>
      <select v-model.number="speed" class="speed" :aria-label="t('goalkeeper.replay.speed')">
        <option :value="0.1">×0.1</option>
        <option :value="0.25">×0.25</option>
        <option :value="0.5">×0.5</option>
        <option :value="1">×1</option>
      </select>
      <button class="btn sm primary" :title="t('goalkeeper.replay.captureHint')" @click="capture">
        📷 {{ t('goalkeeper.replay.capture') }}
      </button>
      <button
        class="btn sm"
        :class="{ active: drawing }"
        :disabled="rec.on"
        :title="t('goalkeeper.replay.drawHint')"
        @click="setDrawing(!drawing)"
      >
        ✏️ {{ t('goalkeeper.replay.draw') }}
      </button>
      <button
        v-if="canRecord"
        class="btn sm"
        :class="{ active: rec.on }"
        :title="t('goalkeeper.replay.record.hint')"
        @click="rec.on ? stopRecording() : startRecording()"
      >
        <template v-if="rec.on">■ {{ t('goalkeeper.replay.record.stop') }}</template>
        <template v-else>⏺ {{ t('goalkeeper.replay.record.start') }}</template>
      </button>
      <button class="btn sm ghost" :title="t('goalkeeper.replay.fullscreen')" @click="toggleFullscreen">⛶</button>
    </div>
    <p v-if="rec.failed" class="small error-box">{{ t('goalkeeper.replay.record.failed') }}</p>
    <div v-if="scene" class="spread foot">
      <div class="row toggles">
        <label v-for="k in ['angle', 'trail', 'labels'] as const" :key="k" class="check small">
          <input v-model="toggles[k]" type="checkbox" />{{ t(`goalkeeper.replay.toggle.${k}`) }}
        </label>
      </div>
      <small class="muted">
        {{
          t('goalkeeper.replay.quality', {
            keeper: Math.round(scene.quality.keeper_pct),
            ball: Math.round(scene.quality.ball_pct),
          })
        }}
      </small>
    </div>
  </section>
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
.head h3 {
  margin: 0;
}
.tight {
  gap: 2px;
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
.overlay {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
  align-items: center;
  justify-content: center;
  padding: 20px;
  text-align: center;
  background: rgba(8, 14, 20, 0.72);
}
.info {
  position: absolute;
  top: 10px;
  left: 10px;
  display: grid;
  gap: 2px;
  padding: 8px 12px;
  border-radius: var(--radius);
  background: rgba(8, 14, 20, 0.72);
  pointer-events: none;
  max-width: min(60%, 420px);
}
.views {
  position: absolute;
  top: 10px;
  right: 10px;
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 4px;
  max-width: 55%;
}
.views button {
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.18);
  background: rgba(8, 14, 20, 0.72);
  color: #dbe7f0;
  font-size: 12px;
  cursor: pointer;
}
.views button.on {
  border-color: var(--accent);
  color: var(--accent);
}
.rec {
  position: absolute;
  bottom: 10px;
  left: 10px;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(8, 14, 20, 0.8);
}
.rec i {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--danger);
}
.bar {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.timeline {
  position: relative;
  flex: 1;
  min-width: 140px;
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
  margin-left: -1px;
  border-radius: 2px;
  background: #fff;
  pointer-events: auto;
}
.tick.save {
  background: var(--accent-2);
}
.tick.goal {
  background: var(--danger);
}
.time {
  min-width: 52px;
  text-align: right;
}
.speed {
  width: auto;
}
.btn.active {
  border-color: var(--accent);
  color: var(--accent);
}
.foot {
  flex-wrap: wrap;
  gap: 8px;
}
.toggles {
  gap: 12px;
  flex-wrap: wrap;
}
</style>
