<script setup lang="ts">
// The court marked on the views of the video: the list of the views (how much of the video each one covers),
// then for one of them its reference picture where the owner clicks the court's marks (corners, where the lines
// meet, the top of the net) and, if they wish, a few points along its lines. The camera is fitted on those
// clicks as they are made and the court it gives is drawn over the picture: right when the drawing follows the
// real lines. A plan of the court tells which mark is asked. The picture zooms (wheel) and moves (drag).
import { computed, inject, onUnmounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import CourtPlan from '../components/CourtPlan.vue'
import {
  api,
  type Clicks,
  type CourtLine,
  type Fit,
  type Mark,
  type MatchInfo,
  type Outline,
  type Point,
  type ViewState,
} from '../lib/api'
import { duration, metres, number, percent } from '../lib/format'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t, te } = useI18n()
const router = useRouter()
const reload = inject<() => Promise<void>>('reload', async () => {})
/** the view asked in the address; a match with one view opens it at once */
const viewId = computed<number | null>(() => {
  if (props.arg !== undefined && props.arg !== '' && !Number.isNaN(Number(props.arg))) return Number(props.arg)
  return props.info.views.length === 1 ? props.info.views[0].id : null
})
const single = computed(() => props.info.views.length <= 1)
const to = (view?: number) => ({
  name: 'volleyball-match',
  params: { id: props.match, tab: 'court', ...(view === undefined ? {} : { arg: String(view) }) },
})

// ---- one view: its picture, the clicks, the fit ----------------------------------------------------------
const state = ref<ViewState | null>(null)
const clicks = ref<Clicks>({ points: {}, lines: {} })
const fit = ref<Fit | null>(null)
const outline = ref<Outline | null>(null)
const fitError = ref('')
const error = ref('')
const saving = ref(false)
const active = ref('')
const dirty = ref(false)
const enhanced = ref(false)
const saved = ref(false)

type Target = { key: string; kind: 'mark' | 'line'; name: string; label: string; floor: boolean }
const text = (group: 'marks' | 'lines', name: string) =>
  te(`volleyball.court.${group}.${name}`) ? t(`volleyball.court.${group}.${name}`) : name.replace(/_/g, ' ')
const targets = computed<Target[]>(() => {
  if (!state.value) return []
  const marks = state.value.marks.map((m) => ({
    key: `m:${m.name}`,
    kind: 'mark' as const,
    name: m.name,
    label: text('marks', m.name),
    floor: m.z === 0,
  }))
  const lines = state.value.lines.map((l) => ({
    key: `l:${l.name}`,
    kind: 'line' as const,
    name: l.name,
    label: text('lines', l.name),
    floor: l.a[2] === 0 && l.b[2] === 0,
  }))
  // the floor first (it is what places the camera), then what is in the air
  return [...marks.filter((m) => m.floor), ...marks.filter((m) => !m.floor), ...lines]
})
const target = computed(() => targets.value.find((x) => x.key === active.value) || null)
const placed = (x: Target) =>
  x.kind === 'mark' ? !!clicks.value.points[x.name] : (clicks.value.lines[x.name]?.length || 0) >= 2
const count = (x: Target) => clicks.value.lines[x.name]?.length || 0
const floorDone = computed(() => targets.value.filter((x) => x.kind === 'mark' && x.floor && placed(x)).length)
const FLOOR_MIN = 4
const errorOf = (x: Target) =>
  x.kind === 'mark'
    ? fit.value?.points.find((p) => p.name === x.name) || null
    : fit.value?.lines.find((l) => l.name === x.name) || null
/** how far, in pixels, the fitted court passes from what was clicked */
const gapOf = (x: Target): number => {
  const found = errorOf(x)
  if (!found) return 0
  return ('error_px' in found ? found.error_px : found.rms_px) ?? 0
}
/** the first mark of the floor not clicked yet (the corners come first in the list) */
function nextTarget() {
  const todo = targets.value.find((x) => x.kind === 'mark' && x.floor && !placed(x))
  active.value = todo ? todo.key : ''
}

async function open(view: number) {
  state.value = null
  error.value = ''
  saved.value = false
  try {
    const found = await api.view(props.match, view)
    state.value = found
    clicks.value = {
      points: { ...(found.clicks?.points || {}) },
      lines: Object.fromEntries(Object.entries(found.clicks?.lines || {}).map(([k, v]) => [k, [...v]])),
    }
    fit.value = found.fit
    outline.value = found.outline
    fitError.value = ''
    dirty.value = false
    resetZoom()
    if (found.fit) active.value = ''
    else nextTarget()
  } catch (e) {
    error.value = (e as Error).message
  }
}
watch(viewId, (view) => (view == null ? (state.value = null) : open(view)), { immediate: true })

// the fit follows the clicks, a moment after the last one
let waiting: number | undefined
let asked = 0
function refit() {
  dirty.value = true
  saved.value = false
  clearTimeout(waiting)
  waiting = window.setTimeout(async () => {
    if (viewId.value == null) return
    const mine = ++asked
    try {
      const found = await api.fit(props.match, viewId.value, clicks.value)
      if (mine !== asked) return
      fit.value = found.fit || null
      outline.value = found.outline || null
      fitError.value = found.error || ''
    } catch (e) {
      if (mine === asked) fitError.value = (e as Error).message
    }
  }, 250)
}
onUnmounted(() => clearTimeout(waiting))

// ---- the picture: zoom with the wheel, move by dragging, click to place -----------------------------------
const stage = ref<HTMLElement | null>(null)
const zoom = reactive({ k: 1, x: 0, y: 0 })
const MAX_ZOOM = 8
let drag: { x: number; y: number; ox: number; oy: number; moved: boolean; id: number } | null = null
const dragging = ref(false)
function clampPan() {
  const el = stage.value
  if (!el) return
  const w = el.clientWidth
  const h = el.clientHeight
  zoom.x = Math.min(0, Math.max(w - w * zoom.k, zoom.x))
  zoom.y = Math.min(0, Math.max(h - h * zoom.k, zoom.y))
}
function zoomAt(factor: number, cx?: number, cy?: number) {
  const el = stage.value
  if (!el) return
  const box = el.getBoundingClientRect()
  const px = cx === undefined ? box.width / 2 : cx - box.left
  const py = cy === undefined ? box.height / 2 : cy - box.top
  const k = Math.min(MAX_ZOOM, Math.max(1, zoom.k * factor))
  // the point under the pointer stays under it
  zoom.x = px - ((px - zoom.x) / zoom.k) * k
  zoom.y = py - ((py - zoom.y) / zoom.k) * k
  zoom.k = k
  clampPan()
}
function resetZoom() {
  zoom.k = 1
  zoom.x = 0
  zoom.y = 0
}
function wheel(event: WheelEvent) {
  zoomAt(event.deltaY < 0 ? 1.25 : 0.8, event.clientX, event.clientY)
}
function where(event: MouseEvent): Point | null {
  const el = stage.value
  if (!el || !state.value) return null
  const box = el.getBoundingClientRect()
  const [w, h] = state.value.size
  const x = ((event.clientX - box.left - zoom.x) / (box.width * zoom.k)) * w
  const y = ((event.clientY - box.top - zoom.y) / (box.height * zoom.k)) * h
  if (x < 0 || y < 0 || x > w || y > h) return null
  return [Math.round(x * 10) / 10, Math.round(y * 10) / 10]
}
function down(event: PointerEvent) {
  if (event.button !== 0 && event.button !== 1) return
  drag = { x: event.clientX, y: event.clientY, ox: zoom.x, oy: zoom.y, moved: false, id: event.pointerId }
}
function move(event: PointerEvent) {
  if (!drag) return
  const dx = event.clientX - drag.x
  const dy = event.clientY - drag.y
  if (!drag.moved && Math.hypot(dx, dy) < 5) return
  if (!drag.moved) {
    drag.moved = true
    dragging.value = true
    stage.value?.setPointerCapture(drag.id)
  }
  zoom.x = drag.ox + dx
  zoom.y = drag.oy + dy
  clampPan()
}
function cancel() {
  drag = null
  dragging.value = false
}
function up(event: PointerEvent) {
  const was = drag
  drag = null
  dragging.value = false
  if (!was || was.moved || event.button !== 0) return
  place(event)
}
function place(event: MouseEvent) {
  const x = target.value
  const at = where(event)
  if (!x || !at) return
  if (x.kind === 'mark') {
    clicks.value.points[x.name] = at
    nextTarget()
  } else {
    clicks.value.lines[x.name] = [...(clicks.value.lines[x.name] || []), at]
  }
  refit()
}
function clear(x: Target) {
  if (x.kind === 'mark') delete clicks.value.points[x.name]
  else delete clicks.value.lines[x.name]
  active.value = x.key
  refit()
}
function clearAll() {
  if (!confirm(t('volleyball.court.confirmRestart'))) return
  clicks.value = { points: {}, lines: {} }
  fit.value = null
  outline.value = null
  nextTarget()
  refit()
}

async function save() {
  if (viewId.value == null) return
  saving.value = true
  error.value = ''
  try {
    const found = await api.saveView(props.match, viewId.value, clicks.value)
    state.value = found
    fit.value = found.fit
    outline.value = found.outline
    dirty.value = false
    saved.value = true
    await reload()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
async function unmark() {
  if (viewId.value == null || !confirm(t('volleyball.court.confirmClear'))) return
  try {
    await api.clearView(props.match, viewId.value)
    await reload()
    if (single.value) open(viewId.value)
    else router.push(to())
  } catch (e) {
    error.value = (e as Error).message
  }
}

const path = (points: Point[]) => points.map((p, k) => `${k ? 'L' : 'M'}${p[0]} ${p[1]}`).join(' ')
// On the plan, what is in the air is drawn beside the court, out from the sideline it stands over: the net's
// top a little out, the antenna's top further (they would all sit on the end of the centre line otherwise).
const out = (x: number, z: number) => {
  if (!state.value || z <= 0) return x
  const side = x < state.value.court.width / 2 ? -1 : 1
  return x + side * (z > state.value.court.net_height + 0.01 ? 1.25 : 0.65)
}
/** a mark on the plan: [along, across] */
const planMark = (m: Mark): Point => [m.y, out(m.x, m.z)]
/** a line on the plan, end to end */
const planLine = (l: CourtLine): [Point, Point] => {
  if (l.a[2] <= 0 && l.b[2] <= 0)
    return [
      [l.a[1], l.a[0]],
      [l.b[1], l.b[0]],
    ]
  // an antenna stands up: on the plan, the stretch between the net's top and its own
  if (l.a[0] === l.b[0] && l.a[1] === l.b[1])
    return [
      [l.a[1], out(l.a[0], l.a[2])],
      [l.b[1], out(l.b[0], l.b[2])],
    ]
  // the net's top band: beside the centre line it hangs over
  return [
    [l.a[1] + 0.35, l.a[0]],
    [l.b[1] + 0.35, l.b[0]],
  ]
}
const air = (name: string) => /^(net_|antenna|post_)/.test(name)
const pictureUrl = computed(() =>
  state.value ? (enhanced.value ? state.value.picture_enhanced : state.value.picture) : '',
)
const transform = computed(() => `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.k})`)
/** the size of what is drawn on the picture, kept the same on screen whatever the zoom */
const unit = computed(() => (state.value ? state.value.size[0] / 1000 / zoom.k : 1))
const next = computed(() => {
  // once saved: where to go on
  if (!saved.value) return null
  const other = props.info.views.find((v) => !v.marked && v.id !== viewId.value)
  return other ? { to: to(other.id), text: t('volleyball.court.nextView') } : null
})
</script>

<template>
  <!-- the views -->
  <div v-if="viewId == null" class="stack big">
    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('volleyball.court.title') }}</h2>
          <small>{{ t('volleyball.court.help') }}</small>
        </div>
      </header>
      <p v-if="!info.views.length" class="notice">{{ t('volleyball.court.noViews') }}</p>
      <p v-else class="notice">{{ t('volleyball.court.manyViews', { n: info.views.length }) }}</p>
    </section>
    <div class="cards">
      <RouterLink v-for="v in info.views" :key="v.id" class="panel view" :to="to(v.id)">
        <img :src="api.pictureUrl(match, v.id)" loading="lazy" alt="" />
        <div class="spread">
          <div class="stack tight">
            <b>{{ t('volleyball.court.view', { n: v.id + 1 }) }}</b>
            <small>
              <template v-if="v.seconds != null">{{ duration(v.seconds) }}</template>
              <template v-if="v.share != null">
                · {{ t('volleyball.court.share', { pct: percent(v.share) }) }}</template
              >
            </small>
          </div>
          <span v-if="v.marked" class="badge" :class="v.quality === 'poor' ? 'error' : 'done'">
            {{ t(v.quality ? `volleyball.court.quality.${v.quality}` : 'volleyball.court.marked') }}
          </span>
          <span v-else class="go">{{ t('volleyball.court.mark') }} →</span>
        </div>
      </RouterLink>
    </div>
  </div>

  <!-- one view -->
  <div v-else class="stack big">
    <div class="spread">
      <div class="row">
        <RouterLink v-if="!single" class="btn ghost sm" :to="to()">← {{ t('volleyball.court.views') }}</RouterLink>
        <div class="stack tight">
          <h2>{{ t('volleyball.court.title') }}</h2>
          <small>{{ t('volleyball.court.helpOne') }}</small>
        </div>
      </div>
      <div class="row">
        <RouterLink v-if="next" class="btn sm" :to="next.to">{{ next.text }} →</RouterLink>
        <span v-if="saved && !dirty" class="ok small">✓ {{ t('volleyball.court.saved') }}</span>
        <button v-if="state?.fit" class="btn ghost sm danger" type="button" @click="unmark">
          {{ t('volleyball.court.clear') }}
        </button>
        <button class="btn primary" type="button" :disabled="!fit || saving || !dirty" @click="save">
          {{ saving ? t('volleyball.saving') : t('volleyball.save') }}
        </button>
      </div>
    </div>
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!state && !error" class="muted">{{ t('volleyball.loading') }}</p>

    <div v-if="state" class="marker">
      <div class="stack">
        <div
          ref="stage"
          class="picture"
          :class="{ aiming: !!target, dragging }"
          :style="{ aspectRatio: `${state.size[0]} / ${state.size[1]}` }"
          @wheel.prevent="wheel"
          @pointerdown="down"
          @pointermove="move"
          @pointerup="up"
          @pointercancel="cancel"
        >
          <div class="zoomed" :style="{ transform }">
            <img :src="pictureUrl" alt="" draggable="false" />
            <svg :viewBox="`0 0 ${state.size[0]} ${state.size[1]}`" preserveAspectRatio="none">
              <g v-if="outline" class="drawn">
                <path
                  v-for="line in outline"
                  :key="line.name"
                  :d="path(line.px)"
                  :class="{ air: air(line.name) }"
                  :style="{ strokeWidth: 2.2 * unit }"
                />
              </g>
              <template v-for="x in targets" :key="x.key">
                <g v-if="x.kind === 'mark' && clicks.points[x.name]" class="click" :class="{ on: active === x.key }">
                  <circle
                    :cx="clicks.points[x.name][0]"
                    :cy="clicks.points[x.name][1]"
                    :r="9 * unit"
                    :style="{ strokeWidth: 2 * unit }"
                  />
                  <circle :cx="clicks.points[x.name][0]" :cy="clicks.points[x.name][1]" :r="1.8 * unit" class="dot" />
                </g>
                <g v-else-if="x.kind === 'line'" class="click line" :class="{ on: active === x.key }">
                  <circle v-for="(p, k) in clicks.lines[x.name] || []" :key="k" :cx="p[0]" :cy="p[1]" :r="4 * unit" />
                </g>
              </template>
            </svg>
          </div>
        </div>
        <div class="spread">
          <div class="row">
            <div class="seg sm" role="group" :aria-label="t('volleyball.court.zoom')">
              <button type="button" :title="t('volleyball.court.zoomOut')" @click="zoomAt(0.8)">−</button>
              <button type="button" :title="t('volleyball.court.zoomReset')" @click="resetZoom">
                {{ Math.round(zoom.k * 100) }} %
              </button>
              <button type="button" :title="t('volleyball.court.zoomIn')" @click="zoomAt(1.25)">+</button>
            </div>
            <label class="check small" :title="t('volleyball.court.enhancedHelp')">
              <input v-model="enhanced" type="checkbox" />{{ t('volleyball.court.enhanced') }}
            </label>
          </div>
          <small>{{ t('volleyball.court.zoomHelp') }}</small>
        </div>
      </div>

      <aside class="panel side">
        <CourtPlan
          :length="state.court.length"
          :width="state.court.width"
          :attack="state.court.attack_line"
          :margin="1.6"
          :ends="{
            A: { name: t('volleyball.court.endA'), color: '#e8eef4' },
            B: { name: t('volleyball.court.endB'), color: '#e8eef4' },
          }"
        >
          <g class="plan-lines">
            <line
              v-for="l in state.lines"
              :key="l.name"
              :x1="planLine(l)[0][0]"
              :y1="planLine(l)[0][1]"
              :x2="planLine(l)[1][0]"
              :y2="planLine(l)[1][1]"
              :class="{ on: active === `l:${l.name}`, done: (clicks.lines[l.name]?.length || 0) >= 2 }"
              @click="active = `l:${l.name}`"
            >
              <title>{{ text('lines', l.name) }}</title>
            </line>
          </g>
          <g class="plan-marks">
            <circle
              v-for="m in state.marks"
              :key="m.name"
              :cx="planMark(m)[0]"
              :cy="planMark(m)[1]"
              :r="active === `m:${m.name}` ? 0.58 : 0.4"
              :class="{ on: active === `m:${m.name}`, done: !!clicks.points[m.name], air: m.z > 0 }"
              @click="active = `m:${m.name}`"
            >
              <title>{{ text('marks', m.name) }}</title>
            </circle>
          </g>
        </CourtPlan>
        <small>{{ t('volleyball.court.planHelp') }}</small>

        <p v-if="target" class="notice">
          <b>{{ target.label }}</b><br />
          {{ t(target.kind === 'line' ? 'volleyball.court.clickLine' : 'volleyball.court.clickMark') }}
        </p>
        <p v-else-if="!fit" class="notice">{{ t('volleyball.court.pickTarget') }}</p>

        <p v-if="floorDone < FLOOR_MIN" class="notice warn">
          {{ t('volleyball.court.need', { n: FLOOR_MIN, done: floorDone }) }}
        </p>
        <p v-else-if="fitError" class="notice warn">{{ fitError }}</p>
        <div v-else-if="fit" class="fit" :class="fit.quality">
          <b>{{ t(`volleyball.court.quality.${fit.quality}`) }}</b>
          <small>
            {{ t('volleyball.court.gap', { px: number(fit.rms_px, 1) }) }} ·
            {{
              t('volleyball.court.camera', {
                high: metres(fit.camera.position[2]),
                fov: number(fit.camera.fov_deg, 0),
              })
            }}
          </small>
          <small>{{ t(`volleyball.court.advice.${fit.quality}`) }}</small>
        </div>

        <ol class="targets">
          <li
            v-for="x in targets"
            :key="x.key"
            :class="{ on: active === x.key, done: placed(x), optional: !(x.kind === 'mark' && x.floor) }"
            @click="active = x.key"
          >
            <span class="mark" aria-hidden="true">{{
              placed(x) ? '✓' : x.kind === 'mark' && x.floor ? '•' : '+'
            }}</span>
            <span class="label">
              {{ x.label }}
              <small v-if="x.kind === 'line' && count(x)">{{ t('volleyball.court.points', count(x)) }}</small>
              <small v-else-if="x.kind === 'line'">{{ t('volleyball.court.line') }}</small>
              <small v-else-if="!x.floor && !placed(x)">{{ t('volleyball.court.inAir') }}</small>
            </span>
            <small v-if="errorOf(x) && placed(x)" class="err" :class="{ far: gapOf(x) > 12 }">
              {{ number(gapOf(x), 0) }} px
            </small>
            <button
              v-if="placed(x) || count(x)"
              class="btn ghost sm"
              type="button"
              :title="t('volleyball.remove')"
              :aria-label="t('volleyball.remove')"
              @click.stop="clear(x)"
            >
              ×
            </button>
          </li>
        </ol>
        <button class="btn ghost sm restart" type="button" @click="clearAll">
          {{ t('volleyball.court.restart') }}
        </button>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.view {
  color: inherit;
  padding: 10px;
}
.view:hover {
  border-color: var(--accent);
}
.view img {
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: cover;
  border-radius: var(--radius);
  background: var(--panel-2);
}
.ok {
  color: var(--accent-2);
  font-weight: 600;
}
.marker {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1fr) 340px;
  align-items: start;
}
@media (max-width: 1000px) {
  .marker {
    grid-template-columns: 1fr;
  }
}
.picture {
  position: relative;
  border-radius: var(--radius);
  overflow: hidden;
  background: #000;
  user-select: none;
  touch-action: none;
  cursor: grab;
}
.picture.aiming {
  cursor: crosshair;
}
.picture.dragging {
  cursor: grabbing;
}
.zoomed {
  position: absolute;
  inset: 0;
  transform-origin: 0 0;
}
.zoomed img,
.zoomed svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
.drawn path {
  fill: none;
  stroke: #5cf2a6;
  opacity: 0.9;
}
.drawn path.air {
  stroke: #ff5a5f;
}
.click circle {
  fill: rgba(79, 216, 255, 0.15);
  stroke: var(--accent);
}
.click .dot {
  fill: var(--accent);
  stroke: none;
}
.click.on circle {
  stroke: var(--orange);
}
.click.line circle {
  fill: var(--orange);
  stroke: none;
}
.side {
  gap: 10px;
}
.plan-lines line {
  stroke: transparent;
  stroke-width: 0.5;
  cursor: pointer;
}
.plan-lines line.done {
  stroke: rgba(92, 242, 166, 0.55);
  stroke-width: 0.22;
}
.plan-lines line.on {
  stroke: var(--orange);
  stroke-width: 0.3;
}
.plan-marks circle {
  fill: #0b1520;
  stroke: #e8eef4;
  stroke-width: 0.1;
  cursor: pointer;
}
.plan-marks circle.air {
  stroke-dasharray: 0.18 0.12;
}
.plan-marks circle.done {
  fill: var(--accent-2);
  stroke: #04121c;
}
.plan-marks circle.on {
  fill: var(--orange);
  stroke: #fff;
}
.targets {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 2px;
  max-height: 340px;
  overflow-y: auto;
}
.targets li {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 5px 8px;
  border: 1px solid transparent;
  border-radius: var(--radius);
  cursor: pointer;
  font-size: 14px;
}
.targets li:hover {
  background: rgba(255, 255, 255, 0.04);
}
.targets li.on {
  border-color: var(--orange);
}
.targets .mark {
  width: 18px;
  text-align: center;
  color: var(--muted);
  flex: none;
}
.targets li.done .mark {
  color: var(--accent-2);
}
.targets .label {
  flex: 1;
  display: grid;
}
.targets li.optional .label {
  color: var(--muted);
}
.targets .err {
  font-variant-numeric: tabular-nums;
}
.targets .err.far {
  color: var(--orange);
}
.fit {
  display: grid;
  gap: 4px;
  padding: 10px 12px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
}
.fit.good {
  border-color: var(--accent-2);
}
.fit.good b {
  color: var(--accent-2);
}
.fit.fair b {
  color: var(--orange);
}
.fit.poor {
  border-color: var(--danger);
}
.fit.poor b {
  color: var(--danger);
}
.restart {
  justify-self: start;
}
</style>
