<script setup lang="ts">
/**
 * Plays a synthetic match (lib/sim) as if it were a video, with the demo HUD or the
 * overlays of the setup steps on top. Used by the landing page and the demo.
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { HudSettings, Mode } from '../lib/api'
import { defaultHud, playerColors } from '../lib/hud'
import { drawCourtOverlay, drawDetections, drawHud } from '../lib/sim/hud'
import { buildMatch, type V2 } from '../lib/sim/match'
import { SceneRenderer, VH, VW, type CameraKey } from '../lib/sim/render'

const props = withDefaults(
  defineProps<{
    mode?: Mode
    seed?: number
    level?: 'club' | 'pro'
    startScore?: [number, number]
    rallies?: number
    camera?: CameraKey
    hud?: HudSettings | null
    names?: string[]
    teams?: [string, string]
    overlay?: 'none' | 'court' | 'players' | 'hud'
    cornerOffset?: V2[]
    logo?: string
    controls?: boolean
    speed?: number
  }>(),
  {
    mode: 'doubles',
    seed: 7,
    level: 'club',
    startScore: () => [0, 0],
    rallies: 8,
    camera: 'broadcast',
    hud: null,
    names: () => ['Léa', 'Malik', 'Inès', 'Tom'],
    teams: () => ['Team A', 'Team B'],
    overlay: 'hud',
    cornerOffset: () => [],
    logo: '',
    controls: false,
    speed: 1,
  },
)
const playing = defineModel<boolean>('playing', { default: true })
const { t } = useI18n()

const wrap = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
// starts just after the fade-in, so a paused or off-screen player never shows a black frame
const time = ref(0.6)
const match = computed(() =>
  buildMatch({
    mode: props.mode,
    seed: props.seed,
    level: props.level,
    startScore: props.startScore,
    rallies: props.rallies,
  }),
)
const duration = computed(() => match.value.duration)
const renderer = new SceneRenderer(props.camera)
const logoImg = shallowRef<HTMLImageElement | null>(null)
const visible = ref(true)
const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

watch(
  () => props.logo,
  (src) => {
    if (!src) {
      logoImg.value = null
      return
    }
    const img = new Image()
    img.onload = () => (logoImg.value = img)
    img.src = src
  },
  { immediate: true },
)
watch(match, () => (time.value = 0.6))

let raf = 0
let last = 0
let ro: ResizeObserver | null = null
let io: IntersectionObserver | null = null

function resize() {
  const c = canvas.value
  const w = wrap.value
  if (!c || !w) return
  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const cw = Math.max(1, Math.round(w.clientWidth * dpr))
  c.width = cw
  c.height = Math.round((cw * VH) / VW)
  paint()
}

function paint() {
  const c = canvas.value
  if (!c) return
  const ctx = c.getContext('2d')
  if (!ctx) return
  ctx.setTransform(c.width / VW, 0, 0, c.height / VH, 0, 0)
  renderer.setCamera(props.camera)
  const m = match.value
  const tt = time.value
  const frame = renderer.draw(ctx, m, tt)
  const hud = props.hud ?? defaultHud()
  if (props.overlay === 'hud') {
    drawHud(ctx, { hud, match: m, frame, t: tt, names: props.names, teams: props.teams, logo: logoImg.value })
  } else if (props.overlay === 'court') {
    drawCourtOverlay(ctx, frame, props.cornerOffset, hud.accent)
  } else if (props.overlay === 'players') {
    drawDetections(ctx, frame, props.names, playerColors(hud, m.mode))
  }
  // a short fade where the "video" loops
  const edge = Math.min(tt, duration.value - tt)
  if (edge < 0.35) {
    ctx.fillStyle = `rgba(0,0,0,${1 - edge / 0.35})`
    ctx.fillRect(0, 0, VW, VH)
  }
}

function tick(now: number) {
  raf = requestAnimationFrame(tick)
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0
  last = now
  if (!playing.value || !visible.value) return
  time.value = (time.value + dt * props.speed) % duration.value
  paint()
}

onMounted(() => {
  if (reduced) {
    playing.value = false
    time.value = match.value.rallies[0]?.shots[1]?.t0 ?? 3
  }
  ro = new ResizeObserver(resize)
  if (wrap.value) ro.observe(wrap.value)
  io = new IntersectionObserver((es) => (visible.value = es.some((e) => e.isIntersecting)))
  if (wrap.value) io.observe(wrap.value)
  resize()
  raf = requestAnimationFrame(tick)
  if (props.controls) window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  cancelAnimationFrame(raf)
  ro?.disconnect()
  io?.disconnect()
  window.removeEventListener('keydown', onKey)
})
// redraw on any change while paused
watch(
  () => [
    props.hud,
    props.overlay,
    props.camera,
    props.names,
    props.teams,
    props.cornerOffset,
    logoImg.value,
    match.value,
  ],
  () => paint(),
  { deep: true },
)

function seek(e: Event) {
  time.value = Number((e.target as HTMLInputElement).value)
  paint()
}
/** 10 s jumps, like the player of a real analysis (buttons, J / K) */
const SKIP_S = 10
function skip(seconds: number) {
  time.value = Math.min(Math.max(0, time.value + seconds), Math.max(0, duration.value - 0.05))
  paint()
}
function onKey(e: KeyboardEvent) {
  if (!visible.value || !wrap.value?.offsetParent || e.ctrlKey || e.metaKey || e.altKey) return
  const el = e.target as HTMLElement | null
  if (
    el &&
    (el.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName)) &&
    (el as HTMLInputElement).type !== 'range'
  )
    return
  const k = e.key.toLowerCase()
  if (k !== 'j' && k !== 'k') return
  e.preventDefault()
  skip(k === 'j' ? -SKIP_S : SKIP_S)
}
const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
defineExpose({ match, time })
</script>

<template>
  <div class="sim">
    <div ref="wrap" class="screen">
      <canvas ref="canvas" role="img" :aria-label="t('demo.videoAlt')" />
      <button v-if="!playing && !controls" class="big-play" :aria-label="t('demo.play')" @click="playing = true">
        <svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true">
          <path d="M8 5v14l11-7z" fill="currentColor" />
        </svg>
      </button>
    </div>
    <div v-if="controls" class="controls">
      <button
        class="btn sm ghost icon"
        :aria-label="playing ? t('demo.pause') : t('demo.play')"
        @click="playing = !playing"
      >
        <svg v-if="playing" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
          <path d="M7 5h4v14H7zm6 0h4v14h-4z" fill="currentColor" />
        </svg>
        <svg v-else viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
          <path d="M8 5v14l11-7z" fill="currentColor" />
        </svg>
      </button>
      <button
        class="btn sm ghost skip"
        :title="t('job.skip.back')"
        :aria-label="t('job.skip.back')"
        @click="skip(-SKIP_S)"
      >
        −10 s <kbd>J</kbd>
      </button>
      <button
        class="btn sm ghost skip"
        :title="t('job.skip.forward')"
        :aria-label="t('job.skip.forward')"
        @click="skip(SKIP_S)"
      >
        +10 s <kbd>K</kbd>
      </button>
      <input
        type="range"
        min="0"
        :max="duration"
        step="0.05"
        :value="time"
        :aria-label="t('demo.seek')"
        @input="seek"
      />
      <span class="small muted time">{{ fmt(time) }} / {{ fmt(duration) }}</span>
    </div>
  </div>
</template>

<style scoped>
.sim {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.screen {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #05090d;
  border-radius: var(--radius);
  overflow: hidden;
}
canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.big-play {
  position: absolute;
  inset: 0;
  margin: auto;
  width: 64px;
  height: 64px;
  border-radius: 50%;
  border: 0;
  background: rgba(79, 216, 255, 0.9);
  color: #04121c;
  display: grid;
  place-items: center;
  cursor: pointer;
}
.controls {
  display: flex;
  align-items: center;
  gap: 10px;
}
.controls input {
  flex: 1;
}
.icon {
  padding: 0;
  width: 34px;
}
.skip {
  gap: 5px;
  padding: 0 7px;
  white-space: nowrap;
}
.time {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
</style>
