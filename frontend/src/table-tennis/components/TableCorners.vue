<script setup lang="ts">
// The four corners of the table placed on a picture of the video, in any order (the server puts them in the engine's);
// once in place, the lines of the table and the net are drawn over the picture, and the two ends are named. A margin
// around the picture takes a corner the camera does not see. `close` shows the table large, to check it or move a corner
// finely.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { apply, homography } from '../../lib/court'
import type { Point } from '../lib/api'
import { CORNERS, lines } from '../lib/table'

const props = defineProps<{
  width: number
  height: number
  locked?: boolean
  /** the corners are in the engine's order: the table can be drawn, and its ends named */
  ordered: boolean
  close?: boolean
  /** the middle of each end line, and what to write there */
  ends?: { at: Point; name: string; side: number | null }[]
}>()
const corners = defineModel<Point[]>({ required: true })
const emit = defineEmits<{ moved: []; placed: [] }>()
const { t } = useI18n()

/** the share of the picture shown around it */
const MARGIN = 0.05
const mx = computed(() => props.width * MARGIN)
const my = computed(() => props.height * MARGIN)
const whole = computed(() => ({
  x: -mx.value,
  y: -my.value,
  w: props.width + 2 * mx.value,
  h: props.height + 2 * my.value,
}))
/** the part of it shown: it stays still while a corner is moved */
const seen = ref(whole.value)
watch(
  () => [props.close, whole.value, corners.value.length] as const,
  () => {
    const xs = corners.value.map((c) => c[0])
    const ys = corners.value.map((c) => c[1])
    const all = whole.value
    if (!props.close || xs.length !== 4) {
      seen.value = all
      return
    }
    const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const w = Math.min(all.w, 1.7 * Math.max(right - left, ((bottom - top) * all.w) / all.h))
    const h = (w * all.h) / all.w
    seen.value = { x: (left + right - w) / 2, y: (top + bottom - h) / 2, w, h }
  },
  { immediate: true },
)
const inner = computed(() => {
  const { x, y, w, h } = seen.value
  const [left, top, width, height] = [-x / w, -y / h, props.width / w, props.height / h].map((v) => `${100 * v}%`)
  return { left, top, width, height }
})

const svg = ref<SVGSVGElement | null>(null)
const dragging = ref<number | null>(null)
function toImage(ev: PointerEvent): Point {
  const r = svg.value!.getBoundingClientRect()
  const x = ((ev.clientX - r.left) / r.width) * seen.value.w + seen.value.x
  const y = ((ev.clientY - r.top) / r.height) * seen.value.h + seen.value.y
  const keep = (v: number, low: number, high: number) => Math.round(Math.min(high, Math.max(low, v)) * 10) / 10
  return [keep(x, -mx.value, props.width + mx.value), keep(y, -my.value, props.height + my.value)]
}
function place(i: number, at: Point) {
  const c = [...corners.value]
  c[i] = at
  corners.value = c
  emit('moved')
}
function down(ev: PointerEvent) {
  if (props.locked || corners.value.length >= 4) return
  place(corners.value.length, toImage(ev))
  if (corners.value.length === 3) setTimeout(() => emit('placed'))
}
function grab(i: number, ev: PointerEvent) {
  if (props.locked) return
  dragging.value = i
  svg.value?.setPointerCapture(ev.pointerId)
}
function move(ev: PointerEvent) {
  if (dragging.value !== null) place(dragging.value, toImage(ev))
}
/** a corner moved pixel by pixel with the arrow keys (Shift: ten at a time) */
function nudge(i: number, ev: KeyboardEvent) {
  const by = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[ev.key]
  if (!by || props.locked) return
  ev.preventDefault()
  const step = ev.shiftKey ? 10 : 1
  place(i, [corners.value[i][0] + by[0] * step, corners.value[i][1] + by[1] * step])
}
const drawn = computed(() => {
  if (!props.ordered || corners.value.length !== 4) return []
  const h = homography(CORNERS, corners.value)
  return h ? lines().map((l) => ({ a: apply(h, l.a), b: apply(h, l.b), net: !!l.net })) : []
})
</script>

<template>
  <div class="corners" :style="{ aspectRatio: `${whole.w} / ${whole.h}` }">
    <div class="inner" :style="inner"><slot /></div>
    <svg
      ref="svg"
      :viewBox="`${seen.x} ${seen.y} ${seen.w} ${seen.h}`"
      :class="{ locked }"
      @pointerdown="down"
      @pointermove="move"
      @pointerup="dragging = null"
      @pointercancel="dragging = null"
    >
      <line
        v-for="(l, i) in drawn"
        :key="i"
        :x1="l.a[0]"
        :y1="l.a[1]"
        :x2="l.b[0]"
        :y2="l.b[1]"
        :class="l.net ? 'net' : 'paint'"
      />
      <g v-for="(e, i) in ordered ? ends : []" :key="`e${i}`" class="end" :class="e.side === null ? '' : `p${e.side}`">
        <text :x="e.at[0]" :y="e.at[1]" text-anchor="middle" :font-size="seen.h / 33">{{ e.name }}</text>
      </g>
      <g
        v-for="(c, i) in corners"
        :key="i"
        class="corner"
        tabindex="0"
        role="button"
        :aria-label="t('tt.setup.corner', { n: i + 1 })"
        @pointerdown.stop="grab(i, $event)"
        @keydown="nudge(i, $event)"
      >
        <circle :cx="c[0]" :cy="c[1]" :r="seen.h / 42" class="grip" />
        <circle :cx="c[0]" :cy="c[1]" :r="seen.h / (close ? 240 : 120)" class="dot" />
      </g>
    </svg>
  </div>
</template>

<style scoped>
.corners {
  position: relative;
  width: 100%;
  background: #05090d;
  border-radius: var(--radius);
  overflow: hidden;
}
.inner {
  position: absolute;
  background: #000;
}
.inner :slotted(img),
.inner :slotted(video) {
  display: block;
  width: 100%;
  height: 100%;
  user-select: none;
}
svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  touch-action: none;
}
svg.locked {
  cursor: progress;
}
.paint,
.net {
  stroke: #ffe14d;
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
}
.net {
  stroke: #ff8a4d;
  stroke-dasharray: 6 4;
}
.corner {
  cursor: grab;
  outline: none;
}
.grip {
  fill: rgba(79, 216, 255, 0.16);
  stroke: var(--accent);
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
}
.dot {
  fill: #fff;
}
.corner:focus-visible .grip {
  stroke: #fff;
  stroke-width: 3;
}
.end text {
  fill: #fff;
  font-weight: 700;
  paint-order: stroke;
  stroke: #0a121a;
  stroke-width: 6px;
}
.end.p0 text {
  stroke: #0f6d92;
}
.end.p1 text {
  stroke: #8a560a;
}
</style>
