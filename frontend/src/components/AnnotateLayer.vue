<script setup lang="ts">
/**
 * Drawing layer over a frozen picture (the 3D replay, paused): lines, arrows, rectangles,
 * zones, free strokes and notes, for a coach's diagram. Fills its parent, which must be
 * positioned. The parent exports the picture and calls paint() to add the drawing to it.
 */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import {
  COLORS,
  drawShape,
  drawShapes,
  hitShape,
  isEmpty,
  movedShape,
  TOOLS,
  type Shape,
  type Tool,
} from '../lib/annotate'

const emit = defineEmits<{ close: []; download: [] }>()
const { t } = useI18n()

const layer = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
/** a drawing tool, or the hand that moves what is already drawn */
const tool = ref<Tool | 'move'>('arrow')
const ALL_TOOLS: (Tool | 'move')[] = ['move', ...TOOLS]
/** the drawing being moved by the hand: its index, what it was, where the drag started */
let grab: { index: number; from: Shape; start: [number, number] } | null = null
const grabbing = ref(false)
const overShape = ref(false)
const color = ref(COLORS[0])
const width = ref(2)
const shapes = ref<Shape[]>([])
let current: Shape | null = null
/** a note being typed, placed in fractions of the picture */
const note = ref<{ u: number; v: number; text: string } | null>(null)
const noteInput = ref<HTMLInputElement>()
const NOTE_W = 220
let ro: ResizeObserver | null = null

function redraw() {
  const c = canvas.value
  if (!c) return
  const x = c.getContext('2d')!
  x.clearRect(0, 0, c.width, c.height)
  drawShapes(x, shapes.value, c.width, c.height)
  if (current) drawShape(x, current, c.width, c.height)
}

function resize() {
  const c = canvas.value
  const el = layer.value
  if (!c || !el) return
  const dpr = Math.min(2, window.devicePixelRatio || 1)
  c.width = Math.max(1, Math.round(el.clientWidth * dpr))
  c.height = Math.max(1, Math.round(el.clientHeight * dpr))
  redraw()
}

function at(e: PointerEvent): [number, number] {
  const r = canvas.value!.getBoundingClientRect()
  return [
    Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
    Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
  ]
}

function commitNote() {
  const n = note.value
  note.value = null
  if (n?.text.trim())
    shapes.value.push({ tool: 'text', color: color.value, width: width.value, pts: [[n.u, n.v]], text: n.text.trim() })
  redraw()
}

/** the topmost drawing under a point, or -1 */
function shapeAt(p: [number, number]): number {
  const c = canvas.value!
  const x = c.getContext('2d')!
  for (let k = shapes.value.length - 1; k >= 0; k--)
    if (hitShape(x, shapes.value[k], p[0], p[1], c.width, c.height)) return k
  return -1
}

function down(e: PointerEvent) {
  if (e.button !== 0) return
  if (note.value) commitNote()
  const p = at(e)
  if (tool.value === 'move') {
    const k = shapeAt(p)
    if (k < 0) return
    canvas.value!.setPointerCapture(e.pointerId)
    grab = { index: k, from: shapes.value[k], start: p }
    grabbing.value = true
    return
  }
  if (tool.value === 'text') {
    // kept inside the picture: a field sticking out makes the browser scroll the view to show it
    const el = layer.value!
    const u = Math.min(p[0], Math.max(0, 1 - (NOTE_W + 8) / el.clientWidth))
    const v = Math.min(p[1], Math.max(0, 1 - 40 / el.clientHeight))
    note.value = { u, v, text: '' }
    // after the browser has finished with this click, or the field loses the focus at once
    setTimeout(() => noteInput.value?.focus({ preventScroll: true }), 0)
    return
  }
  canvas.value!.setPointerCapture(e.pointerId)
  current = { tool: tool.value, color: color.value, width: width.value, pts: [p, p] }
  redraw()
}
function move(e: PointerEvent) {
  const p = at(e)
  if (grab) {
    shapes.value[grab.index] = movedShape(grab.from, p[0] - grab.start[0], p[1] - grab.start[1])
    redraw()
    return
  }
  if (tool.value === 'move') overShape.value = shapeAt(p) >= 0
  if (!current) return
  if (current.tool === 'pen') current.pts.push(p)
  else current.pts[1] = p
  redraw()
}
function up() {
  grab = null
  grabbing.value = false
  if (!current) return
  if (!isEmpty(current)) shapes.value.push(current)
  current = null
  redraw()
}

function undo() {
  if (note.value) note.value = null
  else shapes.value.pop()
  redraw()
}
function clear() {
  shapes.value = []
  note.value = null
  redraw()
}
function onKey(e: KeyboardEvent) {
  if (note.value) {
    if (e.key === 'Escape') note.value = null
    return
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault()
    undo()
  } else if (e.key === 'Escape') emit('close')
}

onMounted(() => {
  ro = new ResizeObserver(resize)
  ro.observe(layer.value!)
  resize()
  window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  ro?.disconnect()
  window.removeEventListener('keydown', onKey)
})
watch(shapes, redraw, { deep: true })

/** paints the drawing on a picture of w x h pixels (the exported capture) */
function paint(x: CanvasRenderingContext2D, w: number, h: number) {
  if (note.value) commitNote()
  drawShapes(x, shapes.value, w, h)
}
defineExpose({ paint })
</script>

<template>
  <div ref="layer" class="annot">
    <canvas
      ref="canvas"
      :class="[tool, { over: overShape, grabbing }]"
      @pointerdown="down"
      @pointermove="move"
      @pointerup="up"
      @pointercancel="up"
    />
    <input
      v-if="note"
      ref="noteInput"
      v-model="note.text"
      class="note"
      type="text"
      maxlength="80"
      :placeholder="t('replay.draw.notePlaceholder')"
      :style="{ left: `${note.u * 100}%`, top: `${note.v * 100}%`, width: `${NOTE_W}px`, color }"
      @keydown.enter="commitNote"
      @blur="commitNote"
    />
    <div class="tools" role="toolbar" :aria-label="t('replay.draw.title')">
      <div class="group">
        <button
          v-for="k in ALL_TOOLS"
          :key="k"
          :class="{ on: tool === k }"
          :title="t(`replay.draw.tool.${k}`)"
          :aria-label="t(`replay.draw.tool.${k}`)"
          @click="tool = k"
        >
          <svg
            viewBox="0 0 24 24"
            width="18"
            height="18"
            aria-hidden="true"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
            stroke-linejoin="round"
          >
            <path
              v-if="k === 'move'"
              d="M8 13V5.5a1.5 1.5 0 0 1 3 0V11m0-.5v-6a1.5 1.5 0 0 1 3 0V11m0-4.5a1.5 1.5 0 0 1 3 0V12m0-2.5a1.5 1.5 0 0 1 3 0V15a6 6 0 0 1-6 6h-1.5a6 6 0 0 1-5-2.7L4.6 14a1.5 1.5 0 0 1 2.5-1.6L8 13.5"
            />
            <path v-else-if="k === 'pen'" d="M4 19c3-1 3-6 6-6s2 5 5 3 2-9 5-10" />
            <path v-else-if="k === 'line'" d="M5 19 19 5" />
            <path v-else-if="k === 'arrow'" d="M5 19 19 5M10 5h9v9" />
            <rect v-else-if="k === 'rect'" x="4" y="6" width="16" height="12" rx="1" />
            <g v-else-if="k === 'zone'">
              <rect
                x="4"
                y="6"
                width="16"
                height="12"
                rx="1"
                fill="currentColor"
                fill-opacity="0.35"
                stroke-dasharray="3 3"
              />
            </g>
            <ellipse v-else-if="k === 'ellipse'" cx="12" cy="12" rx="8" ry="5.5" />
            <path v-else d="M6 6h12M12 6v13" />
          </svg>
        </button>
      </div>
      <div class="group">
        <button
          v-for="c in COLORS"
          :key="c"
          class="swatch"
          :class="{ on: color === c }"
          :style="{ '--c': c }"
          :aria-label="t('replay.draw.color')"
          :title="t('replay.draw.color')"
          @click="color = c"
        />
      </div>
      <div class="group">
        <button
          v-for="n in [1, 2, 3]"
          :key="n"
          :class="{ on: width === n }"
          :title="t('replay.draw.width')"
          :aria-label="t('replay.draw.width')"
          @click="width = n"
        >
          <i class="dot" :style="{ width: `${3 + n * 3}px`, height: `${3 + n * 3}px` }" />
        </button>
      </div>
      <div class="group">
        <button class="txt" :disabled="!shapes.length && !note" :title="t('replay.draw.undoHint')" @click="undo">
          {{ t('replay.draw.undo') }}
        </button>
        <button class="txt" :disabled="!shapes.length" @click="clear">{{ t('replay.draw.clear') }}</button>
      </div>
      <div class="group">
        <button class="txt primary" @click="emit('download')">{{ t('replay.draw.download') }}</button>
        <button class="txt" @click="emit('close')">{{ t('replay.draw.close') }}</button>
      </div>
    </div>
    <div class="tip small">{{ t('replay.draw.hint') }}</div>
  </div>
</template>

<style scoped>
.annot {
  position: absolute;
  inset: 0;
  z-index: 3;
}
canvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  touch-action: none;
}
canvas.text {
  cursor: text;
}
canvas.move {
  cursor: default;
}
canvas.move.over {
  cursor: grab;
}
canvas.move.grabbing {
  cursor: grabbing;
}
.note {
  position: absolute;
  /* its own size: the app's text fields are as wide as their container */
  box-sizing: border-box;
  min-height: 0;
  max-width: calc(100% - 8px);
  padding: 4px 8px;
  border-radius: 6px;
  border: 1px solid currentColor;
  background: rgba(8, 14, 20, 0.9);
  font:
    700 15px Bahnschrift,
    'Segoe UI',
    system-ui,
    sans-serif;
}
.tools {
  position: absolute;
  top: 8px;
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 6px;
  max-width: calc(100% - 16px);
}
.group {
  display: flex;
  gap: 2px;
  padding: 3px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: rgba(8, 14, 20, 0.88);
}
.group button {
  display: grid;
  place-items: center;
  min-width: 30px;
  height: 30px;
  padding: 0 6px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--text);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.group button:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.08);
}
.group button.on {
  background: var(--accent);
  color: #04121c;
}
.group button:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.group button.primary {
  background: linear-gradient(180deg, #5fe0ff, #2fb5e0);
  color: #04121c;
}
.swatch::before {
  content: '';
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--c);
  box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.5);
}
.group button.swatch.on {
  background: rgba(255, 255, 255, 0.16);
  box-shadow: inset 0 0 0 2px var(--c);
}
.dot {
  display: block;
  border-radius: 50%;
  background: currentColor;
}
.tip {
  position: absolute;
  left: 10px;
  bottom: 8px;
  color: rgba(232, 238, 244, 0.7);
  pointer-events: none;
}
@media (max-width: 640px) {
  .tip {
    display: none;
  }
}
</style>
