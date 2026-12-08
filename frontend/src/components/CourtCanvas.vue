<script setup lang="ts">
// The video frame with the 4 court corners. On the court step (`adjust`), a margin around the
// picture takes the corners the camera does not see: a corner is placed there by eye, its pixel is
// then negative or beyond the width / height and is kept as it is. A placed corner is dragged (the
// drag follows the pointer out of the picture and out of the window, and ends wherever the button
// is released) or nudged pixel by pixel (arrow keys, Shift for 10 px, or the buttons and x / y
// fields under the picture on a phone). Every change can be undone.
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Point, PreviewPlayer } from '../lib/api'
import {
  COURT_CORNERS,
  COURT_WIDTH,
  MARGINS,
  MAX_MARGIN,
  NET_Y,
  apply,
  clamp,
  courtLines,
  homography,
  marginFor,
  roundPx,
  withinMargin,
} from '../lib/court'

const props = defineProps<{
  src: string
  width: number
  height: number
  corners: Point[]
  players?: (PreviewPlayer & { color: string; name: string })[]
  cornerLabels: string[]
  /** net projected with the 3D camera (posts + tape), to check the calibration */
  net3d?: { tape: Point[]; posts: [Point, Point][] } | null
  /** player slot to emphasise (its name is being typed) */
  highlight?: number | null
  /** court step: margin around the picture, undo, pixel nudges */
  adjust?: boolean
  /** the other people who could be players (players step): a click on one makes it a player */
  others?: { bbox: [number, number, number, number] }[]
  /** player slot picked by a click, that the next person clicked replaces */
  selected?: number | null
}>()
const emit = defineEmits<{
  'update:corners': [Point[]]
  /** a click on one of `others` (its index) */
  pickOther: [number]
  /** a click on a player's box (its pid) */
  pickPlayer: [number]
}>()
const { t } = useI18n()

const svg = ref<SVGSVGElement>()
const rendered = ref(props.width)
const hover = ref<Point | null>(null)
let ro: ResizeObserver | undefined

onMounted(() => {
  ro = new ResizeObserver(() => {
    if (svg.value) rendered.value = svg.value.getBoundingClientRect().width || props.width
  })
  if (svg.value) ro.observe(svg.value)
  window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  ro?.disconnect()
  window.removeEventListener('keydown', onKey)
  release()
})

// ------------------------------------------------------------- what is shown
const margin = ref(0.1)
/** the margin needed to show every placed corner (an earlier calibration may have some far out) */
const needed = computed(() => marginFor(props.corners, props.width, props.height))
const shownMargin = computed(() => (props.adjust ? Math.max(margin.value, needed.value) : 0))
const view = computed(() => {
  const mx = shownMargin.value * props.width
  const my = shownMargin.value * props.height
  return { x: -mx, y: -my, w: props.width + 2 * mx, h: props.height + 2 * my }
})
function marginBy(d: number) {
  const i = MARGINS.indexOf(shownMargin.value)
  margin.value = MARGINS[clamp(i + d, 0, MARGINS.length - 1)]
}
/** viewBox units per screen pixel, to keep handles a constant on-screen size */
const k = computed(() => view.value.w / Math.max(rendered.value, 1))

const H = computed(() => (props.corners.length === 4 ? homography(COURT_CORNERS, props.corners) : null))
const lines = computed(() => {
  if (!H.value) return []
  return courtLines().map(([a, b]) => [apply(H.value!, a), apply(H.value!, b)])
})
const net = computed(() =>
  H.value ? [apply(H.value, [-0.3, NET_Y]), apply(H.value, [COURT_WIDTH + 0.3, NET_Y])] : null,
)

/** the image pixel under the pointer: outside the picture too, but within what is shown */
function where(e: PointerEvent): Point | null {
  const ctm = svg.value?.getScreenCTM()
  if (!ctm) return null
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse())
  const v = view.value
  return [clamp(p.x, v.x, v.x + v.w), clamp(p.y, v.y, v.y + v.h)]
}
const outside = ([u, v]: Point) => u < 0 || v < 0 || u > props.width || v > props.height
/** a label near the right edge of what is shown goes to the left of its point */
const onLeft = (u: number) => u > view.value.x + view.value.w * 0.75

const focus = ref<number | null>(null) // the corner being adjusted
const dragging = ref<number | null>(null) // the corner following the pointer (magnifier)

// ------------------------------------------------------------- undo
const history = ref<Point[][]>([])
let mine = '' // the last corners emitted here (v-model gives them back)
let nudging: number | null = null // nudges of the same corner in a row are undone at once
const copy = (c: Point[]) => c.map((p) => [p[0], p[1]] as Point)
function emitCorners(next: Point[]) {
  mine = JSON.stringify(next)
  emit('update:corners', next)
}
function remember(before: Point[] = props.corners) {
  history.value.push(copy(before))
  nudging = null
}
// a change made outside (snap to the lines, start again) can be undone too
watch(
  () => props.corners,
  (now, before) => {
    const json = JSON.stringify(now)
    if (json !== mine && before && json !== JSON.stringify(before)) remember(before)
    mine = json
    if (focus.value !== null && focus.value >= now.length) focus.value = null
  },
)
function undo() {
  const last = history.value.pop()
  if (!last) return
  nudging = null
  emitCorners(last)
}

// ------------------------------------------------------------- place and drag
let drag: { i: number; id: number; before: Point[]; offset: Point; from: Point; moved: boolean } | null = null

function onDown(e: PointerEvent) {
  if (e.pointerType === 'mouse' && e.button !== 0) return
  const p = where(e)
  if (!p) return
  // grab the nearest handle under the pointer
  let idx = -1
  let best = 18 * k.value
  props.corners.forEach((c, i) => {
    const d = Math.hypot(c[0] - p[0], c[1] - p[1])
    if (d < best) [idx, best] = [i, d]
  })
  if (idx >= 0) {
    grab(e, idx, p, false)
  } else if (props.corners.length === 4 && pickAt(p)) {
    e.preventDefault()
  } else if (props.corners.length < 4) {
    remember()
    const next = [...props.corners, [roundPx(p[0]), roundPx(p[1])] as Point]
    emitCorners(next)
    grab(e, next.length - 1, p, true) // a new corner follows the pointer until the button is released
  }
}
/** A click in a person's box, a player's or another one's: the smallest box under the pointer
 * (the one in front, when two overlap) says which. */
function pickAt([u, v]: Point): boolean {
  const boxes = [
    ...(props.players ?? []).map((pl) => ({ bbox: pl.bbox, go: () => emit('pickPlayer', pl.pid) })),
    ...(props.others ?? []).map((o, i) => ({ bbox: o.bbox, go: () => emit('pickOther', i) })),
  ].filter(({ bbox: b }) => u >= b[0] && u <= b[2] && v >= b[1] && v <= b[3])
  if (!boxes.length) return false
  const area = (b: number[]) => (b[2] - b[0]) * (b[3] - b[1])
  boxes.sort((a, b) => area(a.bbox) - area(b.bbox))[0].go()
  return true
}
/** A tap on a corner only picks it (for the nudges); it moves once the pointer has moved 3 px, and
 * keeps its offset from the pointer, so grabbing it off-centre does not make it jump. */
function grab(e: PointerEvent, i: number, p: Point, placed: boolean) {
  e.preventDefault()
  release()
  focus.value = i
  const c = placed ? p : props.corners[i]
  drag = {
    i,
    id: e.pointerId,
    before: copy(props.corners),
    offset: [c[0] - p[0], c[1] - p[1]],
    from: [e.clientX, e.clientY],
    moved: placed,
  }
  if (placed) dragging.value = i
  try {
    svg.value?.setPointerCapture(e.pointerId)
  } catch {
    /* the window listeners are enough */
  }
  window.addEventListener('pointermove', onDrag)
  window.addEventListener('pointerup', onDrop)
  window.addEventListener('pointercancel', onDrop)
  window.addEventListener('blur', onDrop)
}
function onDrag(e: PointerEvent) {
  if (!drag || e.pointerId !== drag.id) return
  if (!drag.moved) {
    if (Math.hypot(e.clientX - drag.from[0], e.clientY - drag.from[1]) < 3) return
    drag.moved = true
    remember(drag.before)
    dragging.value = drag.i
  }
  const p = where(e)
  if (!p) return
  const v = view.value
  const next = props.corners.slice()
  next[drag.i] = [
    roundPx(clamp(p[0] + drag.offset[0], v.x, v.x + v.w)),
    roundPx(clamp(p[1] + drag.offset[1], v.y, v.y + v.h)),
  ]
  emitCorners(next)
}
function release() {
  window.removeEventListener('pointermove', onDrag)
  window.removeEventListener('pointerup', onDrop)
  window.removeEventListener('pointercancel', onDrop)
  window.removeEventListener('blur', onDrop)
  if (drag) {
    try {
      svg.value?.releasePointerCapture(drag.id)
    } catch {
      /* already released */
    }
  }
}
function onDrop(e: Event) {
  if (!drag || (e instanceof PointerEvent && e.pointerId !== drag.id)) return
  release()
  drag = null
  dragging.value = null
}
function onHover(e: PointerEvent) {
  hover.value = drag ? null : where(e)
}

// ------------------------------------------------------------- pixel by pixel
const step = ref(1) // pixels per button press
const focusPx = computed<Point | null>(() => (focus.value !== null ? (props.corners[focus.value] ?? null) : null))
function setCorner(i: number, p: Point) {
  if (nudging !== i) remember()
  nudging = i
  const next = props.corners.slice()
  next[i] = withinMargin(p, props.width, props.height)
  emitCorners(next)
}
function nudge(du: number, dv: number) {
  const p = focusPx.value
  if (focus.value === null || !p) return
  setCorner(focus.value, [p[0] + du, p[1] + dv])
}
function setCoord(axis: 0 | 1, e: Event) {
  const input = e.target as HTMLInputElement
  const p = focusPx.value
  const value = Number(input.value)
  if (focus.value !== null && p && input.value.trim() !== '' && Number.isFinite(value)) {
    setCorner(focus.value, axis === 0 ? [value, p[1]] : [p[0], value])
  }
  input.value = String(focusPx.value?.[axis] ?? '')
}
const ARROWS: Record<string, Point> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
function onKey(e: KeyboardEvent) {
  const d = ARROWS[e.key]
  const target = e.target
  if (!props.adjust || !d || !focusPx.value || e.altKey || e.ctrlKey || e.metaKey) return
  if (
    target instanceof HTMLElement &&
    (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))
  )
    return
  e.preventDefault()
  const n = e.shiftKey ? 10 : 1
  nudge(d[0] * n, d[1] * n)
}
/** a cross with a gap on the exact pixel of the corner being adjusted, so the picture stays visible */
const cross = computed(() => {
  if (!focusPx.value) return ''
  const [u, v] = focusPx.value
  const a = 26 * k.value
  const b = 18 * k.value
  const gap = 16 * k.value
  return `M${u - a} ${v}h${b}m${gap} 0h${b}M${u} ${v - a}v${b}m0 ${gap}v${b}`
})

const loupe = computed(() => {
  if (dragging.value === null) return null
  const p = props.corners[dragging.value]
  if (!p) return null
  const R = 80 * k.value
  const off = 120 * k.value
  const v = view.value
  let lx = p[0] - off
  let ly = p[1] - off
  if (lx - R < v.x) lx = p[0] + off
  if (ly - R < v.y) ly = p[1] + off
  return { p, R, lx, ly, Z: 3 }
})
const pts = (arr: Point[]) => arr.map((p) => p.join(',')).join(' ')
</script>

<template>
  <div class="court-canvas">
    <div v-if="adjust" class="tools">
      <div class="grp" :title="t('setup.canvas.marginHelp')">
        <button
          class="btn sm"
          :disabled="shownMargin <= needed"
          :aria-label="t('setup.canvas.lessMargin')"
          @click="marginBy(-1)"
        >
          −
        </button>
        <span class="small val">{{ t('setup.canvas.margin', { n: Math.round(shownMargin * 100) }) }}</span>
        <button
          class="btn sm"
          :disabled="shownMargin >= MAX_MARGIN"
          :aria-label="t('setup.canvas.moreMargin')"
          @click="marginBy(1)"
        >
          +
        </button>
      </div>
      <button class="btn sm ghost" :disabled="!history.length" @click="undo">↶ {{ t('setup.canvas.undo') }}</button>
    </div>

    <svg
      ref="svg"
      class="stage"
      :viewBox="`${view.x} ${view.y} ${view.w} ${view.h}`"
      :class="{ placing: corners.length < 4 }"
      @pointerdown="onDown"
      @pointermove="onHover"
      @pointerleave="hover = null"
      @dragstart.prevent
    >
      <rect v-if="shownMargin" :x="view.x" :y="view.y" :width="view.w" :height="view.h" class="outside" />
      <image :href="src" x="0" y="0" :width="width" :height="height" preserveAspectRatio="none" />
      <rect
        v-if="shownMargin"
        x="0"
        y="0"
        :width="width"
        :height="height"
        class="edge"
        :stroke-width="1.5 * k"
        :stroke-dasharray="`${6 * k} ${5 * k}`"
      />

      <!-- the other people seen, who could be players: a click makes one a player -->
      <rect
        v-for="(o, i) in others ?? []"
        :key="'o' + i"
        class="other"
        :x="o.bbox[0]"
        :y="o.bbox[1]"
        :width="o.bbox[2] - o.bbox[0]"
        :height="o.bbox[3] - o.bbox[1]"
        :stroke-width="2 * k"
        :stroke-dasharray="`${7 * k} ${5 * k}`"
        rx="4"
      >
        <title>{{ t('setup.pick.other') }}</title>
      </rect>

      <!-- players found by the preview -->
      <g
        v-for="pl in players ?? []"
        :key="pl.pid"
        class="pl"
        :class="{
          dim: (highlight ?? selected) != null && (highlight ?? selected) !== pl.pid,
          on: (highlight ?? selected) === pl.pid,
          pickable: !!others?.length,
        }"
      >
        <rect
          :x="pl.bbox[0]"
          :y="pl.bbox[1]"
          :width="pl.bbox[2] - pl.bbox[0]"
          :height="pl.bbox[3] - pl.bbox[1]"
          :fill="pl.color"
          fill-opacity="0.12"
          :stroke="pl.color"
          :stroke-width="((highlight ?? selected) === pl.pid ? 5 : 3) * k"
          rx="4"
        />
        <rect
          :x="pl.bbox[0]"
          :y="pl.bbox[1] - 26 * k"
          :width="Math.max(60, pl.name.length * 11) * k"
          :height="24 * k"
          :fill="pl.color"
          rx="3"
        />
        <text :x="pl.bbox[0] + 6 * k" :y="pl.bbox[1] - 9 * k" :font-size="16 * k" fill="#04121c" font-weight="700">
          {{ pl.name }}
        </text>
      </g>

      <!-- court model projected through the current corners -->
      <g v-if="lines.length" class="model">
        <line
          v-for="(l, i) in lines"
          :key="i"
          :x1="l[0][0]"
          :y1="l[0][1]"
          :x2="l[1][0]"
          :y2="l[1][1]"
          :stroke-width="2 * k"
        />
        <line
          v-if="net"
          class="net"
          :x1="net[0][0]"
          :y1="net[0][1]"
          :x2="net[1][0]"
          :y2="net[1][1]"
          :stroke-width="2.5 * k"
        />
      </g>
      <polyline v-else-if="corners.length > 1" class="partial" :points="pts(corners)" :stroke-width="2 * k" />

      <!-- 3D check: the net (1.55 m) as the camera model sees it -->
      <g v-if="net3d && corners.length === 4" class="net3d">
        <polyline :points="pts(net3d.tape)" :stroke-width="2 * k" />
        <line
          v-for="(p, i) in net3d.posts"
          :key="'p' + i"
          :x1="p[0][0]"
          :y1="p[0][1]"
          :x2="p[1][0]"
          :y2="p[1][1]"
          :stroke-width="2 * k"
        />
      </g>

      <!-- corner handles -->
      <g v-for="(c, i) in corners" :key="'c' + i" class="handle" :class="{ on: adjust && focus === i }">
        <circle :cx="c[0]" :cy="c[1]" :r="11 * k" :stroke-width="2.5 * k" />
        <circle v-if="!(adjust && focus === i)" :cx="c[0]" :cy="c[1]" :r="2.5 * k" class="dot" />
        <text
          :x="onLeft(c[0]) ? c[0] - 14 * k : c[0] + 14 * k"
          :y="c[1] - 12 * k"
          :text-anchor="onLeft(c[0]) ? 'end' : 'start'"
          :font-size="17 * k"
        >
          {{ i + 1 }} · {{ cornerLabels[i] }}
        </text>
      </g>
      <!-- the corner being adjusted: a cross on its exact pixel -->
      <g v-if="adjust && focusPx" class="aim">
        <path :d="cross" class="shade" :stroke-width="4 * k" />
        <path :d="cross" :stroke-width="1.5 * k" />
      </g>

      <!-- next corner hint -->
      <g v-if="corners.length < 4 && hover && dragging === null" class="hint">
        <circle :cx="hover[0]" :cy="hover[1]" :r="9 * k" :stroke-width="2 * k" />
        <text
          :x="onLeft(hover[0]) ? hover[0] - 14 * k : hover[0] + 14 * k"
          :y="hover[1] - 12 * k"
          :text-anchor="onLeft(hover[0]) ? 'end' : 'start'"
          :font-size="17 * k"
        >
          {{ corners.length + 1 }} · {{ cornerLabels[corners.length] }}
        </text>
      </g>

      <!-- magnifier while dragging -->
      <g v-if="loupe">
        <defs>
          <clipPath id="loupe-clip"><circle :cx="loupe.lx" :cy="loupe.ly" :r="loupe.R" /></clipPath>
        </defs>
        <g clip-path="url(#loupe-clip)">
          <rect
            :x="loupe.lx - loupe.R"
            :y="loupe.ly - loupe.R"
            :width="2 * loupe.R"
            :height="2 * loupe.R"
            class="outside"
          />
          <image
            :href="src"
            :width="width * loupe.Z"
            :height="height * loupe.Z"
            :x="loupe.lx - loupe.p[0] * loupe.Z"
            :y="loupe.ly - loupe.p[1] * loupe.Z"
            preserveAspectRatio="none"
          />
          <line
            :x1="loupe.lx - loupe.R"
            :y1="loupe.ly"
            :x2="loupe.lx + loupe.R"
            :y2="loupe.ly"
            class="cross"
            :stroke-width="1.2 * k"
          />
          <line
            :x1="loupe.lx"
            :y1="loupe.ly - loupe.R"
            :x2="loupe.lx"
            :y2="loupe.ly + loupe.R"
            class="cross"
            :stroke-width="1.2 * k"
          />
        </g>
        <circle :cx="loupe.lx" :cy="loupe.ly" :r="loupe.R" class="loupe-ring" :stroke-width="2.5 * k" />
      </g>
    </svg>

    <!-- always laid out on the court step, so the page does not move when a corner is picked -->
    <div v-if="adjust" class="nudge">
      <template v-if="focusPx && focus !== null">
        <span class="small what">
          {{ t('setup.canvas.adjusting', { name: `${focus + 1} · ${cornerLabels[focus]}` }) }}
          <span v-if="outside(focusPx)" class="muted"> · {{ t('setup.canvas.outside') }}</span>
        </span>
        <label class="coord small"
          >x
          <input
            type="number"
            step="any"
            :value="focusPx[0]"
            :aria-label="t('setup.canvas.xPx')"
            @change="setCoord(0, $event)"
          />
        </label>
        <label class="coord small"
          >y
          <input
            type="number"
            step="any"
            :value="focusPx[1]"
            :aria-label="t('setup.canvas.yPx')"
            @change="setCoord(1, $event)"
          />
        </label>
        <div class="pad" role="group" :aria-label="t('setup.canvas.move')">
          <button class="btn sm" :aria-label="t('setup.canvas.left')" @click="nudge(-step, 0)">←</button>
          <button class="btn sm" :aria-label="t('setup.canvas.up')" @click="nudge(0, -step)">↑</button>
          <button class="btn sm" :aria-label="t('setup.canvas.down')" @click="nudge(0, step)">↓</button>
          <button class="btn sm" :aria-label="t('setup.canvas.right')" @click="nudge(step, 0)">→</button>
          <button class="btn sm ghost" @click="step = step === 1 ? 10 : 1">
            {{ t('setup.canvas.step', { n: step }) }}
          </button>
        </div>
      </template>
      <span v-else class="small muted">{{ t('setup.canvas.nudgeHint') }}</span>
    </div>
  </div>
</template>

<style scoped>
.court-canvas {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.tools {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.grp {
  display: flex;
  align-items: center;
  gap: 6px;
}
.grp .val {
  min-width: 92px;
  text-align: center;
  font-variant-numeric: tabular-nums;
}
.stage {
  width: 100%;
  height: auto;
  display: block;
  border-radius: var(--radius);
  background: #000;
  touch-action: none;
  user-select: none;
  -webkit-user-select: none;
  cursor: default;
}
.stage.placing {
  cursor: crosshair;
}
.outside {
  fill: #1b2731;
}
.edge {
  fill: none;
  stroke: rgba(255, 255, 255, 0.6);
  pointer-events: none;
}
.pl {
  transition: opacity 0.15s;
}
.pl.dim {
  opacity: 0.35;
}
.pl.on rect:first-child {
  filter: drop-shadow(0 0 6px rgba(255, 255, 255, 0.7));
}
.pl.pickable rect:first-child {
  cursor: pointer;
}
.other {
  fill: rgba(255, 255, 255, 0.06);
  stroke: rgba(255, 255, 255, 0.85);
  cursor: pointer;
}
.other:hover {
  fill: rgba(255, 255, 255, 0.18);
}
.model line {
  stroke: #ff3b4e;
  opacity: 0.9;
}
.model line.net {
  stroke: #ffe14f;
}
.net3d polyline,
.net3d line {
  fill: none;
  stroke: #4fd8ff;
  stroke-dasharray: 10 6;
  opacity: 0.95;
}
.partial {
  fill: none;
  stroke: #ff3b4e;
  stroke-dasharray: 8 6;
}
.handle circle {
  fill: rgba(79, 216, 255, 0.18);
  stroke: var(--accent);
  cursor: grab;
}
.handle.on circle {
  fill: rgba(255, 225, 79, 0.08);
  stroke: #ffe14f;
}
.handle circle.dot {
  fill: #fff;
  stroke: none;
}
.handle text,
.hint text {
  fill: #fff;
  font-weight: 700;
  paint-order: stroke;
  stroke: rgba(0, 0, 0, 0.75);
  stroke-width: 4px;
  pointer-events: none;
}
.aim path {
  fill: none;
  stroke: #fff;
  pointer-events: none;
}
.aim path.shade {
  stroke: rgba(0, 0, 0, 0.7);
}
.hint circle {
  fill: none;
  stroke: rgba(255, 255, 255, 0.8);
  stroke-dasharray: 4 4;
  pointer-events: none;
}
.cross {
  stroke: #ff3b4e;
}
.loupe-ring {
  fill: none;
  stroke: var(--accent);
}
.nudge {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 12px;
  /* room for the name and the controls: the page does not move when a corner is picked */
  min-height: 74px;
  align-content: flex-start;
}
.nudge .what {
  flex: 1 1 100%;
}
.coord {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  color: var(--muted);
}
.coord input {
  width: 92px;
  min-height: 34px;
  padding: 0 8px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: #0b1520;
  color: var(--text);
  font: inherit;
  font-variant-numeric: tabular-nums;
}
.pad {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.pad .btn.sm {
  min-width: 38px;
  min-height: 34px;
  font-size: 15px;
}
</style>
