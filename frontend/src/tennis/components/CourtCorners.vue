<script setup lang="ts">
// The court placed on a picture of the video: its four corners or, in padel, the ends of its two service lines. A margin
// around the picture takes a mark the camera does not see: its pixel is then outside the picture, and kept as it is.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { apply, homography } from '../../lib/court'
import type { Point } from '../lib/api'
import { court } from '../lib/court'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const { CORNERS, lines } = court(padel)

const props = defineProps<{ width: number; height: number; locked?: boolean }>()
const corners = defineModel<Point[]>({ required: true })
const emit = defineEmits<{ moved: [] }>()
const { t } = useI18n()

/** the share of the picture shown around it */
const MARGIN = 0.1
const mx = computed(() => props.width * MARGIN)
const my = computed(() => props.height * MARGIN)
const whole = computed(() => ({ w: props.width + 2 * mx.value, h: props.height + 2 * my.value }))
const inner = {
  left: `${(100 * MARGIN) / (1 + 2 * MARGIN)}%`,
  top: `${(100 * MARGIN) / (1 + 2 * MARGIN)}%`,
  width: `${100 / (1 + 2 * MARGIN)}%`,
  height: `${100 / (1 + 2 * MARGIN)}%`,
}

const svg = ref<SVGSVGElement | null>(null)
const dragging = ref<number | null>(null)
function toImage(ev: PointerEvent): Point {
  const r = svg.value!.getBoundingClientRect()
  const x = ((ev.clientX - r.left) / r.width) * whole.value.w - mx.value
  const y = ((ev.clientY - r.top) / r.height) * whole.value.h - my.value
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
  if (!props.locked && corners.value.length < 4) place(corners.value.length, toImage(ev))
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
  const h = corners.value.length === 4 ? homography(CORNERS, corners.value) : null
  return h ? lines().map((l) => ({ a: apply(h, l.a), b: apply(h, l.b), net: !!l.net })) : []
})
</script>

<template>
  <div class="court-picture" :style="{ aspectRatio: `${whole.w} / ${whole.h}` }">
    <div class="inner" :style="inner"><slot /></div>
    <svg
      ref="svg"
      :viewBox="`${-mx} ${-my} ${whole.w} ${whole.h}`"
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
      <g
        v-for="(c, i) in corners"
        :key="i"
        class="corner"
        tabindex="0"
        role="button"
        :aria-label="t(`tennis.${padel ? 'padel' : 'setup'}.c${i + 1}`)"
        @pointerdown.stop="grab(i, $event)"
        @keydown="nudge(i, $event)"
      >
        <circle :cx="c[0]" :cy="c[1]" :r="height / 60" />
        <text :x="c[0]" :y="c[1] - height / 40" text-anchor="middle" :font-size="height / 32">{{ i + 1 }}</text>
      </g>
    </svg>
  </div>
</template>

<style scoped>
.court-picture {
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
  cursor: default;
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
}
.corner circle {
  fill: rgba(79, 216, 255, 0.35);
  stroke: var(--accent);
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
}
.corner:focus-visible {
  outline: none;
}
.corner:focus-visible circle {
  stroke: #fff;
  stroke-width: 3;
}
.corner text {
  fill: #fff;
  font-weight: 700;
  paint-order: stroke;
  stroke: #000;
  stroke-width: 4px;
}
</style>
