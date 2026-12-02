<script setup lang="ts">
// Calibrating a camera in the browser (PC or phone): pick a mark on the plan, tap it on the picture; a few points
// along the lines; the fit runs as you go and lays the pitch lines over the picture, so you see at once whether
// it is right. Saving writes the clicks and runs the real calibration on the PC (the pitch size included).
// A mark the camera does not see (a corner out of frame) is placed by eye in the margin around the picture: its
// pixel is then outside the image (negative, or beyond the width / height) and is sent as it is. A placed point is
// dragged (the drag follows the pointer out of the picture and ends wherever the button is released) and nudged
// pixel by pixel (arrow keys, Shift for 10 px, or the buttons and x / y fields under the picture, for a phone).
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, followJob, isRunning, type Job } from '../lib/api'
import { num } from '../lib/format'

type Px = [number, number]
interface Mark {
  name: string
  label: string
  /** pitch metres */
  x: number
  y: number
}
interface PitchLine {
  name: string
  label: string
  axis: 'x' | 'y'
  value: number
}
interface CalibrationState {
  width: number
  height: number
  seconds: number | null
  at_s: number
  size: { length_m: number; width_m: number }
  marks: Mark[]
  lines: PitchLine[]
  clicks: { points: { name: string; px: Px }[]; lines: { name: string; px: Px[] }[] }
  /** the cameras already calibrated: where they stand, as shares of the pitch's length and width */
  others: { camera: string; x: number; y: number }[]
}
interface Fit {
  rms_px: number
  verdict: 'good' | 'fair' | 'poor'
  points: { name: string; error_px: number }[]
  /** the pitch as the fitted camera sees it: runs of image points */
  overlay: { grid: Px[][]; lines: Px[][] }
  camera: { x: number; y: number; height_m: number | null }
}
/** a placed point: a mark, or the k-th point of a line */
interface Target {
  kind: 'mark' | 'line'
  name: string
  k?: number
}
type Change =
  | { kind: 'mark'; name: string; before?: Px }
  | { kind: 'line'; name: string }
  | { kind: 'move'; target: Target; before: Px; nudge: boolean }

/** arg: the camera */
const props = defineProps<{ match: string; arg?: string }>()
const { t } = useI18n()
const camera = computed(() => props.arg || '')
const state = ref<CalibrationState | null>(null)
const error = ref('')
/** mark name -> [u, v] */
const points = ref<Record<string, Px>>({})
/** line name -> [[u, v], ...] */
const lines = ref<Record<string, Px[]>>({})
/** what was added, to take it back */
const history = ref<Change[]>([])
const selected = ref<{ kind: 'mark' | 'line'; name: string } | null>(null)
/** the quick fit: overlay, errors, camera place */
const fit = ref<Fit | null>(null)
const fitError = ref('')
const fitting = ref(false)
const showLines = ref(true)
const zoom = ref(1)
const atS = ref(5)
const job = ref<Job | null>(null)
const viewport = ref<HTMLElement | null>(null)
const svg = ref<SVGSVGElement | null>(null)
/** the placed point being adjusted */
const focus = ref<Target | null>(null)
/** pixels per nudge button press */
const step = ref(1)
let stop: (() => void) | null = null
let timer: number | undefined
let asked = 0
let dragging: { target: Target; id: number; before: Px; offset: Px; from: Px; moved: boolean; done: boolean } | null = null
// room shown around the picture, as a share of its size on each side, for the marks out of frame
const MARGINS = [0, 0.1, 0.25, 0.5, 1]
const FARTHEST = MARGINS[MARGINS.length - 1]
const margin = ref(0.1)

const ORDER = [
  'top-left corner', 'top-right corner', 'bottom-right corner', 'bottom-left corner', 'halfway line, top end',
  'halfway line, bottom end', 'centre spot', 'left goal, top post', 'left goal, bottom post', 'right goal, top post',
  'right goal, bottom post',
]

onMounted(async () => {
  try {
    const s = (await api.calibration(props.match, camera.value)) as CalibrationState
    state.value = s
    atS.value = s.at_s
    points.value = Object.fromEntries(s.clicks.points.map((p) => [p.name, p.px]))
    lines.value = Object.fromEntries(s.clicks.lines.map((l) => [l.name, l.px]))
    selected.value = { kind: 'mark', name: ORDER.find((n) => !points.value[n]) || ORDER[0] }
    refit(0)
  } catch (e) {
    error.value = (e as Error).message
  }
})
onMounted(() => window.addEventListener('keydown', onKey))
onUnmounted(() => {
  stop?.()
  clearTimeout(timer)
  window.removeEventListener('keydown', onKey)
  release()
})

const W = computed(() => state.value?.width || 1280)
const H = computed(() => state.value?.height || 720)
// the margin shown: the one chosen, or more when a point already lies farther out (an earlier calibration)
const needed = computed(() => {
  let out = 0
  for (const [u, v] of [...Object.values(points.value), ...Object.values(lines.value).flat()]) {
    out = Math.max(out, -u / W.value, u / W.value - 1, -v / H.value, v / H.value - 1)
  }
  return MARGINS.find((m) => m >= out - 1e-9) ?? FARTHEST
})
const shownMargin = computed(() => Math.max(margin.value, needed.value))
const view = computed(() => {
  const mx = shownMargin.value * W.value
  const my = shownMargin.value * H.value
  return { x: -mx, y: -my, w: W.value + 2 * mx, h: H.value + 2 * my }
})
const marginBy = (d: number) => {
  margin.value = MARGINS[Math.min(MARGINS.length - 1, Math.max(0, MARGINS.indexOf(shownMargin.value) + d))]
}
const frameUrl = computed(() => api.frameUrl(props.match, camera.value, atS.value))
const label = (kind: 'mark' | 'line', name: string) =>
  (kind === 'mark' ? state.value?.marks : state.value?.lines)?.find((m) => m.name === name)?.label || name
const placedMarks = computed(() => Object.keys(points.value).length)
const linePoints = computed(() => Object.values(lines.value).reduce((s, l) => s + l.length, 0))
const errorOf = (name: string) => fit.value?.points.find((p) => p.name === name)?.error_px
const off = (name: string) => (errorOf(name) ?? 0) > 6
const stage = ref<HTMLElement | null>(null)
/** the picture's width on screen (it appears once the page is loaded, and zooms) */
const shown = ref(600)
const sizer = new ResizeObserver(([entry]) => {
  shown.value = entry.contentRect.width
})
watch(stage, (el, before) => {
  if (before) sizer.unobserve(before)
  if (el) sizer.observe(el)
})
onUnmounted(() => sizer.disconnect())
// markers about 7 px on screen, whatever the zoom, the margin and the screen
const r = computed(() => (7 * view.value.w) / Math.max(120, shown.value || 600))

const body = () => ({
  at_s: atS.value,
  points: Object.entries(points.value).map(([name, px]) => ({ name, px })),
  lines: Object.entries(lines.value)
    .filter(([, px]) => px.length)
    .map(([name, px]) => ({ name, px })),
})
// the quick fit, a moment after the last change (the newest answer only)
function refit(delay = 500) {
  clearTimeout(timer)
  if (placedMarks.value < 4) {
    fit.value = null
    fitError.value = ''
    return
  }
  timer = window.setTimeout(async () => {
    const mine = ++asked
    fitting.value = true
    try {
      const found = (await api.fitCalibration(props.match, camera.value, body())) as Fit
      if (mine === asked) {
        fit.value = found
        fitError.value = ''
      }
    } catch (e) {
      if (mine === asked) {
        fit.value = null
        fitError.value = (e as Error).message
      }
    } finally {
      if (mine === asked) fitting.value = false
    }
  }, delay)
}

// a point of the picture, in video pixels, from where the pointer is; outside the picture too (negative, or
// beyond W / H), kept inside what is shown (picture and margin) so a point never disappears from view
const round = (v: number) => Math.round(v * 10) / 10
const within = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
function where(event: MouseEvent): Px {
  const el = svg.value!
  const p = el.createSVGPoint()
  p.x = event.clientX
  p.y = event.clientY
  const q = p.matrixTransform(el.getScreenCTM()!.inverse())
  const v = view.value
  return [within(q.x, v.x, v.x + v.w), within(q.y, v.y, v.y + v.h)]
}
// typed or nudged: as far out as the widest margin
const bounded = ([u, v]: Px): Px => [
  round(within(u, -FARTHEST * W.value, (1 + FARTHEST) * W.value)),
  round(within(v, -FARTHEST * H.value, (1 + FARTHEST) * H.value)),
]

const pxOf = (f: Target): Px | undefined => (f.kind === 'mark' ? points.value[f.name] : lines.value[f.name]?.[f.k ?? 0])
function setPx(f: Target, px: Px) {
  if (f.kind === 'mark') points.value = { ...points.value, [f.name]: px }
  else lines.value = { ...lines.value, [f.name]: lines.value[f.name].map((q, i) => (i === f.k ? px : q)) }
}
const focusPx = computed<Px | null>(() => (focus.value && pxOf(focus.value)) || null)
// a cross with a gap on the exact pixel, so the picture under it stays visible
const cross = computed(() => {
  if (!focusPx.value) return ''
  const [u, v] = focusPx.value
  const a = r.value * 2.4
  const b = r.value * 1.8
  const gap = r.value * 1.2
  return `M${u - a} ${v}h${b}m${gap} 0h${b}M${u} ${v - a}v${b}m0 ${gap}v${b}`
})
const isFocus = (kind: 'mark' | 'line', name: string, k?: number) =>
  focus.value?.kind === kind && focus.value.name === name && (kind === 'mark' || focus.value.k === k)
const outside = ([u, v]: Px) => u < 0 || v < 0 || u > W.value || v > H.value
// a mark whose name would run past the right edge: the name goes to its left when there is more room there
const onRight = ([u]: Px, text: string) => {
  const room = view.value.x + view.value.w - u
  const left = u - view.value.x
  return r.value * (1.4 + 0.95 * text.length) > room && left > room
}
const focusLabel = computed(() => {
  const f = focus.value
  if (!f) return ''
  return f.kind === 'mark' ? label('mark', f.name) : t('football.calibrate.linePoint', { line: label('line', f.name), n: (f.k ?? 0) + 1 })
})

// a tap on the picture or its margin: the selected mark goes there, or one more point on the selected line
function place(event: MouseEvent) {
  if (dragging || !selected.value) return
  const [u, v] = where(event)
  const px: Px = [round(u), round(v)]
  const { kind, name } = selected.value
  if (kind === 'mark') {
    history.value.push({ kind, name, before: points.value[name] })
    points.value = { ...points.value, [name]: px }
    focus.value = { kind, name }
    const next = ORDER.find((n) => !points.value[n])
    if (next) selected.value = { kind: 'mark', name: next }
  } else {
    history.value.push({ kind, name })
    lines.value = { ...lines.value, [name]: [...(lines.value[name] || []), px] }
    focus.value = { kind, name, k: lines.value[name].length - 1 }
  }
  refit()
}
function undo() {
  const last = history.value.pop()
  if (!last) return
  if (last.kind === 'move') {
    if (pxOf(last.target)) setPx(last.target, last.before)
  } else if (last.kind === 'mark') {
    const copy = { ...points.value }
    if (last.before) copy[last.name] = last.before
    else delete copy[last.name]
    points.value = copy
  } else {
    lines.value = { ...lines.value, [last.name]: (lines.value[last.name] || []).slice(0, -1) }
  }
  refit()
}
// a move can be taken back; nudges of the same point in a row are one move
function remember(target: Target, nudged: boolean) {
  const last = history.value[history.value.length - 1]
  const same =
    last?.kind === 'move' && last.nudge && last.target.kind === target.kind && last.target.name === target.name && last.target.k === target.k
  const before = pxOf(target)
  if (!(nudged && same) && before) history.value.push({ kind: 'move', target: { ...target }, before, nudge: nudged })
}
function removeMark(name: string) {
  const copy = { ...points.value }
  delete copy[name]
  points.value = copy
  refit()
}
function clearLine(name: string) {
  lines.value = { ...lines.value, [name]: [] }
  refit()
}

// a placed point can be dragged to fine-tune it (a tap on it only picks it for the nudges). The drag follows the
// pointer out of the picture and out of the window (the pointer is captured, the window listens) and ends wherever
// the button is released; the point keeps its offset from the pointer, so grabbing it off-centre does not move it.
function grab(event: PointerEvent, kind: 'mark' | 'line', name: string, k?: number) {
  event.stopPropagation()
  event.preventDefault()
  const target: Target = kind === 'mark' ? { kind, name } : { kind, name, k }
  focus.value = target
  const start = where(event)
  const px = pxOf(target)
  if (!px) return
  dragging = {
    target,
    id: event.pointerId,
    before: px,
    offset: [px[0] - start[0], px[1] - start[1]],
    from: [event.clientX, event.clientY],
    moved: false,
    done: false,
  }
  try {
    svg.value?.setPointerCapture(event.pointerId)
  } catch {
    /* the window listeners are enough */
  }
  window.addEventListener('pointermove', drag)
  window.addEventListener('pointerup', drop)
  window.addEventListener('pointercancel', drop)
  window.addEventListener('blur', drop)
}
function drag(event: PointerEvent) {
  if (!dragging || dragging.done || event.pointerId !== dragging.id) return
  if (!dragging.moved && Math.hypot(event.clientX - dragging.from[0], event.clientY - dragging.from[1]) < 3) return
  dragging.moved = true
  const [u, v] = where(event)
  const vb = view.value
  setPx(dragging.target, [
    round(within(u + dragging.offset[0], vb.x, vb.x + vb.w)),
    round(within(v + dragging.offset[1], vb.y, vb.y + vb.h)),
  ])
}
function release() {
  window.removeEventListener('pointermove', drag)
  window.removeEventListener('pointerup', drop)
  window.removeEventListener('pointercancel', drop)
  window.removeEventListener('blur', drop)
  if (dragging) {
    try {
      svg.value?.releasePointerCapture(dragging.id)
    } catch {
      /* already released */
    }
  }
}
function drop(event: Event) {
  const id = (event as PointerEvent).pointerId
  if (!dragging || dragging.done || (id !== undefined && id !== dragging.id)) return
  dragging.done = true
  release()
  if (dragging.moved) {
    history.value.push({ kind: 'move', target: dragging.target, before: dragging.before, nudge: false })
    refit(200)
  }
  const ended = dragging
  // the click that follows is not a new point
  setTimeout(() => {
    if (dragging === ended) dragging = null
  }, 0)
}

// pixel by pixel: arrow keys (Shift: 10 px) when the page has the keyboard, buttons and fields on a phone
function nudge(du: number, dv: number) {
  const f = focus.value
  const px = focusPx.value
  if (!f || !px) return
  remember(f, true)
  setPx(f, bounded([px[0] + du, px[1] + dv]))
  refit(400)
}
function setCoord(axis: 0 | 1, event: Event) {
  const input = event.target as HTMLInputElement
  const f = focus.value
  const px = focusPx.value
  const value = Number(input.value)
  if (f && px && input.value !== '' && Number.isFinite(value)) {
    remember(f, true)
    setPx(f, bounded(axis === 0 ? [value, px[1]] : [px[0], value]))
    refit(400)
  }
  input.value = String(focusPx.value?.[axis] ?? '')
}
const ARROWS: Record<string, Px> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
function onKey(event: KeyboardEvent) {
  const d = ARROWS[event.key]
  const target = event.target
  if (!d || !focusPx.value || event.altKey || event.ctrlKey || event.metaKey) return
  if (target instanceof HTMLElement && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) return
  event.preventDefault()
  const n = event.shiftKey ? 10 : 1
  nudge(d[0] * n, d[1] * n)
}

// zoom around the middle of what is shown
function setZoom(z: number) {
  const v = viewport.value
  if (!v) return
  const cx = (v.scrollLeft + v.clientWidth / 2) / v.scrollWidth
  const cy = (v.scrollTop + v.clientHeight / 2) / v.scrollHeight
  zoom.value = z
  nextTick(() => {
    v.scrollLeft = cx * v.scrollWidth - v.clientWidth / 2
    v.scrollTop = cy * v.scrollHeight - v.clientHeight / 2
  })
}
const ZOOMS = [1, 1.5, 2, 3, 4]
const zoomBy = (d: number) => setZoom(ZOOMS[Math.min(ZOOMS.length - 1, Math.max(0, ZOOMS.indexOf(zoom.value) + d))])

// the plan: the pitch seen from above, its marks and lines to pick, the cameras
const P = { w: 300, m: 34 }
const plan = computed(() => {
  const s = state.value?.size || { length_m: 40, width_m: 20 }
  const k = P.w / s.length_m
  return { k, w: P.w + 2 * P.m, h: s.width_m * k + 2 * P.m, L: s.length_m, Wd: s.width_m }
})
const X = (x: number) => P.m + x * plan.value.k
const Y = (y: number) => P.m + y * plan.value.k
const lineEnds = (l: PitchLine): [Px, Px] =>
  l.axis === 'x' ? [[l.value, 0], [l.value, plan.value.Wd]] : [[0, l.value], [plan.value.L, l.value]]
const camAt = (c: { x: number; y: number }) => [
  Math.min(plan.value.w - 8, Math.max(8, X(c.x * plan.value.L))),
  Math.min(plan.value.h - 8, Math.max(8, Y(c.y * plan.value.Wd))),
]
const pick = (kind: 'mark' | 'line', name: string) => {
  selected.value = { kind, name }
  if (kind === 'mark' && points.value[name]) focus.value = { kind, name }
}

const instruction = computed(() => {
  if (!selected.value) return t('football.calibrate.pickFirst')
  const what = label(selected.value.kind, selected.value.name)
  return t(selected.value.kind === 'mark' ? 'football.calibrate.tapMark' : 'football.calibrate.tapLine', { what })
})
const mirrored = computed(() => {
  const f = fit.value
  if (!f) return false
  return (state.value?.others || []).some((o) => Math.hypot(o.x - f.camera.x, o.y - f.camera.y) < 0.15)
})

const running = computed(() => isRunning(job.value))
const back = computed(() => ({ name: 'football-match', params: { id: props.match, tab: 'analysis' } }))
async function save() {
  error.value = ''
  try {
    job.value = await api.saveCalibration(props.match, camera.value, body())
    stop = followJob(job.value.id, async (j) => {
      job.value = j
      if (!isRunning(j) && j.state === 'done') state.value = (await api.calibration(props.match, camera.value)) as CalibrationState
    })
  } catch (e) {
    error.value = (e as Error).message
  }
}
</script>

<template>
  <div class="fb calib">
    <div class="spread">
      <div class="stack tight">
        <h2>{{ t('football.calibrate.title', { camera }) }}</h2>
        <small>{{ t('football.calibrate.help') }}</small>
      </div>
      <RouterLink class="btn ghost sm" :to="back">← {{ t('football.calibrate.back') }}</RouterLink>
    </div>
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!state && !error" class="muted">{{ t('football.loading') }}</p>

    <div v-if="state" class="layout">
      <section class="panel picture">
        <div class="spread tools">
          <div class="row">
            <button class="btn sm" :disabled="zoom === ZOOMS[0]" :aria-label="t('football.calibrate.zoomOut')" @click="zoomBy(-1)">−</button>
            <b class="zoom">{{ Math.round(zoom * 100) }} %</b>
            <button class="btn sm" :disabled="zoom === ZOOMS[ZOOMS.length - 1]" :aria-label="t('football.calibrate.zoomIn')" @click="zoomBy(1)">+</button>
            <button class="btn ghost sm" :disabled="!history.length" @click="undo">↶ {{ t('football.calibrate.undo') }}</button>
          </div>
          <div class="row" :title="t('football.calibrate.marginHelp')">
            <button class="btn sm" :disabled="shownMargin <= needed" :aria-label="t('football.calibrate.marginLess')" @click="marginBy(-1)">−</button>
            <b class="margin">{{ t('football.calibrate.margin', { pct: Math.round(shownMargin * 100) }) }}</b>
            <button class="btn sm" :disabled="shownMargin === FARTHEST" :aria-label="t('football.calibrate.marginMore')" @click="marginBy(1)">+</button>
          </div>
          <label class="check overlay-toggle"><input v-model="showLines" type="checkbox" /> {{ t('football.calibrate.showLines') }}</label>
        </div>
        <div ref="viewport" class="viewport">
          <div ref="stage" class="stage" :style="{ width: `${zoom * 100}%` }">
            <svg
              ref="svg"
              :viewBox="`${view.x} ${view.y} ${view.w} ${view.h}`"
              :style="{ aspectRatio: `${view.w} / ${view.h}` }"
              role="img"
              :aria-label="t('football.calibrate.picture')"
              @click="place"
              @dragstart.prevent
            >
              <rect :x="view.x" :y="view.y" :width="view.w" :height="view.h" class="outside" />
              <image :href="frameUrl" x="0" y="0" :width="W" :height="H" preserveAspectRatio="none" />
              <rect v-if="shownMargin" x="0" y="0" :width="W" :height="H" class="edge" :stroke-width="r / 4" :stroke-dasharray="`${r} ${r}`" />
              <g v-if="fit && showLines" fill="none" stroke-linejoin="round">
                <polyline v-for="(run, k) in fit.overlay.grid" :key="`g${k}`" :points="run.join(' ')" stroke="#ff4fd8" stroke-opacity="0.35" :stroke-width="r / 5" />
                <polyline v-for="(run, k) in fit.overlay.lines" :key="`l${k}`" :points="run.join(' ')" stroke="#ff4fd8" :stroke-width="r / 2.4" />
              </g>
              <g v-for="(pts, name) in lines" :key="name">
                <circle
                  v-for="(px, k) in pts"
                  :key="k"
                  :cx="px[0]"
                  :cy="px[1]"
                  :r="r * 0.7"
                  class="handle"
                  :fill="selected?.name === name ? '#ffb547' : '#4fd8ff'"
                  :fill-opacity="isFocus('line', String(name), k) ? 0.25 : 1"
                  stroke="#0b0b0b"
                  :stroke-width="r / 5"
                  @pointerdown="grab($event, 'line', String(name), k)"
                />
              </g>
              <g v-for="(px, name) in points" :key="name">
                <circle
                  :cx="px[0]"
                  :cy="px[1]"
                  :r="r"
                  class="handle"
                  stroke="#0b0b0b"
                  :stroke-width="r / 4"
                  :fill="off(String(name)) ? '#ff5a5f' : selected?.name === name ? '#ffb547' : '#5cf2a6'"
                  :fill-opacity="isFocus('mark', String(name)) ? 0.25 : 1"
                  @pointerdown="grab($event, 'mark', String(name))"
                />
                <text
                  :x="px[0] + (onRight(px, label('mark', String(name))) ? -1 : 1) * r * 1.4"
                  :y="px[1] - r * 1.2"
                  :font-size="r * 1.7"
                  class="tag"
                  :text-anchor="onRight(px, label('mark', String(name))) ? 'end' : 'start'"
                >
                  {{ label('mark', String(name)) }}
                </text>
              </g>
              <!-- the point being adjusted: see-through, a cross on its exact pixel -->
              <g v-if="focusPx" class="aim" fill="none">
                <circle :cx="focusPx[0]" :cy="focusPx[1]" :r="r * 1.8" stroke="#ffffff" :stroke-width="r / 6" :stroke-dasharray="`${r / 2} ${r / 3}`" />
                <path :d="cross" stroke="#000000" stroke-opacity="0.7" :stroke-width="r / 3" />
                <path :d="cross" stroke="#ffffff" :stroke-width="r / 8" />
              </g>
            </svg>
          </div>
        </div>
        <!-- the room of the adjusting tools is kept whether a point is picked or not: the picture does not jump -->
        <div class="nudge">
          <template v-if="focusPx">
            <span class="what">
              {{ t('football.calibrate.adjust') }} <b>{{ focusLabel }}</b><small v-if="outside(focusPx)"> · {{ t('football.calibrate.outOfPicture') }}</small>
            </span>
            <label class="coord">x <input type="number" step="any" :value="focusPx[0]" :aria-label="t('football.calibrate.xPixels')" @change="setCoord(0, $event)" /></label>
            <label class="coord">y <input type="number" step="any" :value="focusPx[1]" :aria-label="t('football.calibrate.yPixels')" @change="setCoord(1, $event)" /></label>
            <div class="row pad" role="group" :aria-label="t('football.calibrate.move')">
              <button class="btn sm" :aria-label="t('football.calibrate.left')" @click="nudge(-step, 0)">←</button>
              <button class="btn sm" :aria-label="t('football.calibrate.up')" @click="nudge(0, -step)">↑</button>
              <button class="btn sm" :aria-label="t('football.calibrate.down')" @click="nudge(0, step)">↓</button>
              <button class="btn sm" :aria-label="t('football.calibrate.right')" @click="nudge(step, 0)">→</button>
              <button class="btn ghost sm" @click="step = step === 1 ? 10 : 1">{{ t('football.calibrate.step', { px: step }) }}</button>
            </div>
          </template>
          <small v-else class="muted">{{ t('football.calibrate.adjustHelp') }}</small>
        </div>
        <p class="instruction">{{ instruction }}</p>
        <label class="field">
          {{ t('football.calibrate.otherMoment') }}
          <input :value="atS" type="range" min="0" :max="Math.max(1, Math.floor((state.seconds || 60) - 1))" step="1" @change="atS = Number(($event.target as HTMLInputElement).value)" />
        </label>
      </section>

      <aside class="side">
        <section class="panel">
          <h3>1. {{ t('football.calibrate.step1') }}</h3>
          <svg :viewBox="`0 0 ${plan.w} ${plan.h}`" class="plan" role="img" :aria-label="t('football.calibrate.plan')">
            <rect :x="P.m" :y="P.m" :width="P.w" :height="plan.Wd * plan.k" fill="#1d6a3f" rx="3" />
            <g v-for="l in state.lines" :key="l.name" class="pick" @click="pick('line', l.name)">
              <line :x1="X(lineEnds(l)[0][0])" :y1="Y(lineEnds(l)[0][1])" :x2="X(lineEnds(l)[1][0])" :y2="Y(lineEnds(l)[1][1])" stroke="transparent" stroke-width="16" />
              <line
                :x1="X(lineEnds(l)[0][0])"
                :y1="Y(lineEnds(l)[0][1])"
                :x2="X(lineEnds(l)[1][0])"
                :y2="Y(lineEnds(l)[1][1])"
                :stroke="selected?.name === l.name ? '#ffb547' : lines[l.name]?.length ? '#4fd8ff' : '#ffffff'"
                :stroke-width="selected?.name === l.name ? 4 : 2"
              />
            </g>
            <circle :cx="X(plan.L / 2)" :cy="Y(plan.Wd / 2)" :r="3 * plan.k" fill="none" stroke="#ffffff" stroke-opacity="0.6" />
            <g v-for="m in state.marks" :key="m.name" class="pick" @click="pick('mark', m.name)">
              <circle :cx="X(m.x)" :cy="Y(m.y)" r="13" fill="transparent" />
              <circle
                :cx="X(m.x)"
                :cy="Y(m.y)"
                r="6"
                :fill="points[m.name] ? '#5cf2a6' : '#ffffff'"
                :stroke="selected?.name === m.name ? '#ffb547' : '#0b0b0b'"
                :stroke-width="selected?.name === m.name ? 3 : 1"
              />
            </g>
            <g v-for="o in state.others" :key="o.camera" :transform="`translate(${camAt(o).join(' ')})`">
              <circle r="7" fill="#8ea3b7" />
              <text y="-10" text-anchor="middle" class="cam">{{ o.camera }}</text>
            </g>
            <g v-if="fit" :transform="`translate(${camAt(fit.camera).join(' ')})`">
              <circle r="8" fill="#ffb547" stroke="#0b0b0b" />
              <text y="-11" text-anchor="middle" class="cam">{{ camera }}</text>
            </g>
          </svg>
          <small class="muted">{{ t('football.calibrate.planHelp') }}</small>
          <p class="selected"><b>{{ selected ? label(selected.kind, selected.name) : '—' }}</b></p>
        </section>

        <section class="panel">
          <h3>2. {{ t('football.calibrate.step2') }}</h3>
          <small>{{ t('football.calibrate.placed', { marks: t('football.calibrate.marks', placedMarks), points: t('football.calibrate.points', linePoints) }) }}</small>
          <ul class="placed">
            <li v-for="(_, name) in points" :key="name" :class="{ bad: off(String(name)) }">
              <button class="link" @click="pick('mark', String(name))">{{ label('mark', String(name)) }}</button>
              <small v-if="errorOf(String(name)) != null">{{ num(errorOf(String(name))) }} px</small>
              <button class="btn ghost sm x" :aria-label="t('football.calibrate.removeMark', { what: label('mark', String(name)) })" @click="removeMark(String(name))">✕</button>
            </li>
            <template v-for="(pts, name) in lines" :key="name">
              <li v-if="pts.length">
                <button class="link" @click="pick('line', String(name))">{{ label('line', String(name)) }}</button>
                <small>{{ t('football.calibrate.points', pts.length) }}</small>
                <button class="btn ghost sm x" :aria-label="t('football.calibrate.clearLine', { what: label('line', String(name)) })" @click="clearLine(String(name))">✕</button>
              </li>
            </template>
          </ul>
        </section>

        <section class="panel">
          <h3>3. {{ t('football.calibrate.step3') }}</h3>
          <p v-if="placedMarks < 4" class="muted">{{ t('football.calibrate.fromFour') }}</p>
          <p v-else-if="fitting && !fit" class="muted">{{ t('football.calibrate.computing') }}</p>
          <p v-else-if="fitError" class="error-box">{{ fitError }}</p>
          <template v-else-if="fit">
            <p>{{ t('football.calibrate.result', { px: num(fit.rms_px) }) }} <b>{{ t(`football.calibrate.verdict.${fit.verdict}`) }}</b>.</p>
            <p class="muted">
              {{ t('football.calibrate.pinkLines') }}
              <template v-if="fit.camera.height_m"> {{ t('football.calibrate.height', { m: num(fit.camera.height_m) }) }}</template>
            </p>
            <p v-if="mirrored" class="error-box">{{ t('football.calibrate.mirrored') }}</p>
          </template>
          <button class="btn primary" :disabled="!fit || running" @click="save">
            {{ running ? t('football.saving') : t('football.calibrate.save') }}
          </button>
          <p v-if="job && !running && job.state === 'done'" class="notice">
            {{ t('football.calibrate.saved') }} <RouterLink :to="back">{{ t('football.calibrate.back') }}</RouterLink>
          </p>
          <p v-else-if="job && job.state === 'failed'" class="error-box">{{ job.error }}</p>
          <small v-if="running" class="muted">{{ t('football.calibrate.savingHelp') }}</small>
        </section>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.tight {
  gap: 3px;
}
.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 360px;
  gap: 16px;
  align-items: start;
}
.picture {
  gap: 10px;
}
.tools .zoom {
  min-width: 52px;
  text-align: center;
  font-variant-numeric: tabular-nums;
}
.tools .margin {
  min-width: 96px;
  text-align: center;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.overlay-toggle {
  font-size: 13px;
}
.viewport {
  overflow: auto;
  max-height: 72vh;
  border-radius: var(--radius);
  background: #000;
  overscroll-behavior: contain;
}
.stage {
  min-width: 100%;
}
.stage svg {
  display: block;
  width: 100%;
  height: auto;
  cursor: crosshair;
  user-select: none;
  -webkit-user-select: none;
}
.outside {
  fill: #1b2732;
}
.edge {
  fill: none;
  stroke: #ffffff;
  stroke-opacity: 0.55;
  pointer-events: none;
}
.handle {
  cursor: grab;
  touch-action: none;
}
.aim {
  pointer-events: none;
}
.nudge {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  min-height: 72px;
  align-content: start;
}
.nudge .what {
  flex: 1 1 100%;
  font-size: 14px;
}
.nudge .coord {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
}
.nudge .coord input {
  width: 96px;
  font-variant-numeric: tabular-nums;
}
.nudge .pad .btn {
  min-width: 40px;
}
.tag {
  fill: #ffffff;
  paint-order: stroke;
  stroke: #000000;
  stroke-width: 0.6;
  font-weight: 700;
  pointer-events: none;
}
.instruction {
  font-weight: 600;
}
.side {
  display: grid;
  gap: 12px;
}
.plan {
  width: 100%;
  height: auto;
  display: block;
}
.pick {
  cursor: pointer;
}
.cam {
  font-size: 11px;
  font-weight: 700;
  fill: var(--text);
}
.selected {
  font-size: 15px;
}
.placed {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 2px;
}
.placed li {
  display: flex;
  align-items: center;
  gap: 6px;
}
.placed .link {
  flex: 1;
  text-align: left;
  font: inherit;
  font-weight: 600;
  color: var(--text);
  background: transparent;
  border: 0;
  padding: 4px 6px;
  cursor: pointer;
}
.placed li.bad .link {
  color: var(--danger);
}
.placed .x {
  min-height: 26px;
  padding: 0 8px;
}
@media (max-width: 900px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .viewport {
    max-height: 60vh;
  }
}
</style>
