<script setup lang="ts">
// The goal marked on the views of the video (optional): the list of the views, then for one of them its picture
// where the owner clicks the foot and the top of each post. The camera is fitted on those clicks as they are
// made, and the goal it gives is drawn over the picture: right when the drawing follows the real goal. A margin
// around the picture, as on the badminton court step, takes a post the camera does not see whole: its point is
// clicked where it would be, its pixel is then negative or beyond the width / height and is kept as it is.
import { computed, inject, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { duration } from '../../football/lib/format'
import { api, type Clicks, type Fit, type Outline, type Point, type SessionInfo, type ViewState } from '../lib/api'
import { metres, number } from '../lib/format'

const props = defineProps<{ session: string; info: SessionInfo; arg?: string }>()
const { t } = useI18n()
const router = useRouter()
const reload = inject<() => Promise<void>>('reload', async () => {})
const viewId = computed(() => (props.arg ? Number(props.arg) : null))
const to = (view?: number) => ({
  name: 'goalkeeper-session',
  params: { id: props.session, tab: 'goal', ...(view ? { arg: String(view) } : {}) },
})

// ---- one view: its picture, the clicks, the fit ----------------------------------------------------------
const state = ref<ViewState | null>(null)
const clicks = ref<Clicks>({ lens: 'action', side: 'behind', marks: {}, lines: {} })
const fit = ref<Fit | null>(null)
const outline = ref<Outline | null>(null)
const fitError = ref('')
const error = ref('')
const saving = ref(false)
const active = ref('')
const dirty = ref(false)

type Target = { key: string; kind: 'mark' | 'line'; name: string; label: string; required: boolean }
const SWAP: Record<string, string> = { left: 'right', right: 'left' }
/** the post on a side of the picture is the other one of the goal when the camera faces it */
const real = (side: string) => (clicks.value.side === 'front' ? SWAP[side] : side)
const targets = computed<Target[]>(() => {
  if (!state.value) return []
  const out: Target[] = []
  const side = (s: string) => t(`goalkeeper.goal.image.${s}`)
  const mark = (name: string, label: string, required = false) => {
    if (state.value?.marks.includes(name)) out.push({ key: `m:${name}`, kind: 'mark', name, label, required })
  }
  const line = (name: string, label: string) => {
    if (state.value?.lines.includes(name)) out.push({ key: `l:${name}`, kind: 'line', name, label, required: false })
  }
  mark(`${real('left')}_foot`, t('goalkeeper.goal.marks.foot', { side: side('left') }), true)
  mark(`${real('left')}_top`, t('goalkeeper.goal.marks.top', { side: side('left') }), true)
  mark(`${real('right')}_top`, t('goalkeeper.goal.marks.top', { side: side('right') }), true)
  mark(`${real('right')}_foot`, t('goalkeeper.goal.marks.foot', { side: side('right') }), true)
  mark('spot', t('goalkeeper.goal.marks.spot'))
  mark(`area_${real('left')}`, t('goalkeeper.goal.marks.area', { side: side('left') }))
  mark(`area_${real('right')}`, t('goalkeeper.goal.marks.area', { side: side('right') }))
  line('bar', t('goalkeeper.goal.lines.bar'))
  line(`${real('left')}_post`, t('goalkeeper.goal.lines.post', { side: side('left') }))
  line(`${real('right')}_post`, t('goalkeeper.goal.lines.post', { side: side('right') }))
  return out
})
const placed = (target: Target) =>
  target.kind === 'mark' ? !!clicks.value.marks[target.name] : (clicks.value.lines[target.name]?.length || 0) > 0
const count = (target: Target) => clicks.value.lines[target.name]?.length || 0
const requiredDone = computed(() => targets.value.filter((x) => x.required).every(placed))
const nextTarget = () => {
  const todo = targets.value.find((x) => x.required && !placed(x))
  active.value = todo ? todo.key : ''
}

async function open(view: number) {
  state.value = null
  error.value = ''
  try {
    const found = await api.view(props.session, view)
    state.value = found
    clicks.value = {
      lens: found.clicks.lens || 'action',
      side: found.clicks.side === 'front' ? 'front' : 'behind',
      marks: { ...found.clicks.marks },
      lines: Object.fromEntries(Object.entries(found.clicks.lines || {}).map(([k, v]) => [k, [...v]])),
    }
    fit.value = found.fit
    outline.value = found.outline
    fitError.value = ''
    dirty.value = false
    nextTarget()
  } catch (e) {
    error.value = (e as Error).message
  }
}
watch(viewId, (view) => (view ? open(view) : (state.value = null)), { immediate: true })

// the fit follows the clicks, a moment after the last one
let waiting: number | undefined
function refit() {
  dirty.value = true
  clearTimeout(waiting)
  waiting = window.setTimeout(async () => {
    if (!viewId.value) return
    try {
      const found = await api.fit(props.session, viewId.value, clicks.value)
      fit.value = found.fit || null
      outline.value = found.outline || null
      fitError.value = found.error ? t('goalkeeper.goal.notEnough') : ''
    } catch (e) {
      fitError.value = (e as Error).message
    }
  }, 250)
}
onUnmounted(() => clearTimeout(waiting))

// ---- the margin around the picture -----------------------------------------------------------------------
const MARGINS = [0, 0.1, 0.25, 0.5, 1]
const MAX_MARGIN = MARGINS[MARGINS.length - 1]
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const margin = ref(0.1)
const points = computed(() => [...Object.values(clicks.value.marks), ...Object.values(clicks.value.lines).flat()])
/** the margin needed to show every clicked point (a view marked before may have some far out) */
const needed = computed(() => {
  if (!state.value) return 0
  const [w, h] = state.value.size
  let out = 0
  for (const [u, v] of points.value) out = Math.max(out, -u / w, u / w - 1, -v / h, v / h - 1)
  return MARGINS.find((m) => m >= out - 1e-9) ?? MAX_MARGIN
})
const shownMargin = computed(() => Math.max(margin.value, needed.value))
function marginBy(d: number) {
  margin.value = MARGINS[clamp(MARGINS.indexOf(shownMargin.value) + d, 0, MARGINS.length - 1)]
}
/** what is shown, in pixels of the picture: the picture and the margin around it */
const view = computed(() => {
  const [w, h] = state.value?.size || [1, 1]
  const mx = shownMargin.value * w
  const my = shownMargin.value * h
  return { x: -mx, y: -my, w: w + 2 * mx, h: h + 2 * my }
})
const outside = ([u, v]: Point) =>
  !!state.value && (u < 0 || v < 0 || u > state.value.size[0] || v > state.value.size[1])
const outOf = (target: Target) =>
  target.kind === 'mark' && !!clicks.value.marks[target.name] && outside(clicks.value.marks[target.name])

const picture = ref<HTMLElement | null>(null)
const cursor = ref<{ x: number; y: number; w: number; h: number } | null>(null)
/** the pixel of the picture under the pointer: in the margin too, but within what is shown */
function where(event: MouseEvent): Point | null {
  if (!picture.value || !state.value) return null
  const box = picture.value.getBoundingClientRect()
  const v = view.value
  const at = (x: number) => Math.round((x + Number.EPSILON) * 10) / 10
  return [
    at(clamp(v.x + ((event.clientX - box.left) / box.width) * v.w, v.x, v.x + v.w)),
    at(clamp(v.y + ((event.clientY - box.top) / box.height) * v.h, v.y, v.y + v.h)),
  ]
}
function move(event: MouseEvent) {
  if (!picture.value) return
  const box = picture.value.getBoundingClientRect()
  cursor.value = { x: event.clientX - box.left, y: event.clientY - box.top, w: box.width, h: box.height }
}
function click(event: MouseEvent) {
  const target = targets.value.find((x) => x.key === active.value)
  const at = where(event)
  if (!target || !at) return
  if (target.kind === 'mark') {
    clicks.value.marks[target.name] = at
    nextTarget()
  } else {
    clicks.value.lines[target.name] = [...(clicks.value.lines[target.name] || []), at]
  }
  refit()
}
function clear(target: Target) {
  if (target.kind === 'mark') delete clicks.value.marks[target.name]
  else delete clicks.value.lines[target.name]
  active.value = target.key
  refit()
}
function setSide(side: 'behind' | 'front') {
  if (clicks.value.side === side) return
  // the posts were clicked by their side of the picture: they are the other posts of the goal now
  const marks: Record<string, Point> = {}
  for (const [name, at] of Object.entries(clicks.value.marks)) marks[name.replace(/left|right/, (s) => SWAP[s])] = at
  const lines: Record<string, Point[]> = {}
  for (const [name, at] of Object.entries(clicks.value.lines)) lines[name.replace(/left|right/, (s) => SWAP[s])] = at
  clicks.value = { ...clicks.value, side, marks, lines }
  refit()
}
function setLens(lens: string) {
  clicks.value.lens = lens
  refit()
}

/** how well the drawing follows the clicks: the usual gap against the width of the picture */
const quality = computed(() => {
  if (!fit.value || !state.value) return null
  const share = fit.value.rms_px / state.value.size[0]
  return share < 0.006 ? 'good' : share < 0.015 ? 'fair' : 'poor'
})

async function save() {
  if (!viewId.value) return
  saving.value = true
  error.value = ''
  try {
    await api.saveView(props.session, viewId.value, clicks.value)
    await reload()
    router.push(to())
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
async function unmark() {
  if (!viewId.value || !confirm(t('goalkeeper.goal.confirmClear'))) return
  await api.clearView(props.session, viewId.value).catch((e) => (error.value = (e as Error).message))
  await reload()
  router.push(to())
}
const path = (points: Point[]) => points.map((p, k) => `${k ? 'L' : 'M'}${p[0]} ${p[1]}`).join(' ')
const ZOOM = 3
const loupe = computed(() => {
  const c = cursor.value
  if (!c || !state.value || !active.value) return null
  // the picture's place in what is shown, in screen pixels: the loupe shows the margin as black
  const scale = c.w / view.value.w
  const left = -view.value.x * scale
  const top = -view.value.y * scale
  const [w, h] = state.value.size
  return {
    left: `${Math.min(Math.max(c.x + 24, 0), c.w - 150)}px`,
    top: `${c.y > 180 ? c.y - 170 : c.y + 24}px`,
    backgroundImage: `url(${state.value.picture})`,
    backgroundSize: `${w * scale * ZOOM}px ${h * scale * ZOOM}px`,
    backgroundPosition: `${-(c.x - left) * ZOOM + 75}px ${-(c.y - top) * ZOOM + 75}px`,
  }
})
onMounted(() => window.scrollTo({ top: 0 }))
</script>

<template>
  <!-- the views -->
  <div v-if="!viewId" class="stack big">
    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('goalkeeper.goal.title') }}</h2>
          <small>{{ t('goalkeeper.goal.help') }}</small>
        </div>
      </header>
      <ul class="gains">
        <li v-for="k in ['position', 'angle', 'zone', 'metres']" :key="k">{{ t(`goalkeeper.goal.gains.${k}`) }}</li>
      </ul>
      <p v-if="!info.views.length" class="notice">{{ t('goalkeeper.goal.noViews') }}</p>
      <p v-else-if="info.views.length > 6" class="notice">
        {{ t('goalkeeper.goal.manyViews', { n: info.views.length }) }}
      </p>
    </section>
    <div class="cards">
      <RouterLink v-for="v in info.views" :key="v.id" class="panel view" :to="to(v.id)">
        <img :src="api.pictureUrl(session, v.id)" loading="lazy" alt="" />
        <div class="spread">
          <div class="stack tight">
            <b>{{ t('goalkeeper.goal.view', { n: v.id }) }}</b>
            <small
              >{{ duration(v.seconds) }} · {{ v.sequences }}
              {{ t('goalkeeper.analysis.sequences', v.sequences) }}</small
            >
          </div>
          <span v-if="v.marked" class="badge done">{{ t('goalkeeper.goal.marked') }}</span>
          <span v-else class="go">{{ t('goalkeeper.goal.mark') }} →</span>
        </div>
      </RouterLink>
    </div>
  </div>

  <!-- one view -->
  <div v-else class="stack big">
    <div class="spread">
      <RouterLink class="btn ghost sm" :to="to()">← {{ t('goalkeeper.goal.views') }}</RouterLink>
      <div class="row">
        <button v-if="state?.fit" class="btn ghost sm danger" @click="unmark">{{ t('goalkeeper.goal.clear') }}</button>
        <button class="btn primary" :disabled="!fit || !requiredDone || saving || !dirty" @click="save">
          {{ saving ? t('football.saving') : t('football.save') }}
        </button>
      </div>
    </div>
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!state && !error" class="muted">{{ t('football.loading') }}</p>
    <div v-if="state" class="marker">
      <div class="stack tight">
        <div class="tools" :title="t('goalkeeper.goal.marginHelp')">
          <button
            class="btn ghost sm"
            :disabled="shownMargin <= needed"
            :aria-label="t('goalkeeper.goal.lessMargin')"
            @click="marginBy(-1)"
          >
            −
          </button>
          <small>{{ t('goalkeeper.goal.margin', { n: Math.round(shownMargin * 100) }) }}</small>
          <button
            class="btn ghost sm"
            :disabled="shownMargin >= MAX_MARGIN"
            :aria-label="t('goalkeeper.goal.moreMargin')"
            @click="marginBy(1)"
          >
            +
          </button>
        </div>
        <div
          ref="picture"
          class="picture"
          :class="{ aiming: !!active }"
          :style="{ aspectRatio: `${view.w} / ${view.h}` }"
          @click="click"
          @mousemove="move"
          @mouseleave="cursor = null"
        >
          <svg :viewBox="`${view.x} ${view.y} ${view.w} ${view.h}`" preserveAspectRatio="none">
            <image :href="state.picture" x="0" y="0" :width="state.size[0]" :height="state.size[1]" />
            <rect v-if="shownMargin" x="0" y="0" :width="state.size[0]" :height="state.size[1]" class="edge" />
            <g v-if="outline" class="drawn">
              <path v-for="(line, k) in outline.grid" :key="'g' + k" :d="path(line)" class="ground" />
              <path v-for="(line, k) in outline.frame" :key="'f' + k" :d="path(line)" class="frame" />
            </g>
            <template v-for="x in targets" :key="x.key">
              <g v-if="x.kind === 'mark' && clicks.marks[x.name]" :class="{ on: active === x.key }" class="click">
                <circle :cx="clicks.marks[x.name][0]" :cy="clicks.marks[x.name][1]" :r="view.w / 130" />
                <circle :cx="clicks.marks[x.name][0]" :cy="clicks.marks[x.name][1]" :r="view.w / 640" class="dot" />
              </g>
              <g v-else-if="x.kind === 'line'" class="click line">
                <circle v-for="(p, k) in clicks.lines[x.name] || []" :key="k" :cx="p[0]" :cy="p[1]" :r="view.w / 260" />
              </g>
            </template>
          </svg>
          <div v-if="loupe" class="loupe" :style="loupe"><i></i></div>
        </div>
      </div>

      <aside class="panel side">
        <label class="field">
          {{ t('goalkeeper.goal.camera') }}
          <div class="seg sm">
            <button :class="{ on: clicks.side === 'behind' }" @click="setSide('behind')">
              {{ t('goalkeeper.goal.behind') }}
            </button>
            <button :class="{ on: clicks.side === 'front' }" @click="setSide('front')">
              {{ t('goalkeeper.goal.front') }}
            </button>
          </div>
        </label>
        <label class="field">
          {{ t('goalkeeper.goal.lensTitle') }}
          <div class="seg sm">
            <button v-for="l in state.lenses" :key="l" :class="{ on: clicks.lens === l }" @click="setLens(l)">
              {{ t(`goalkeeper.goal.lens.${l}`) }}
            </button>
          </div>
        </label>
        <ol class="targets">
          <li
            v-for="x in targets"
            :key="x.key"
            :class="{ on: active === x.key, done: placed(x), optional: !x.required }"
            @click="active = x.key"
          >
            <span class="mark" aria-hidden="true">{{ placed(x) ? '✓' : x.required ? '•' : '+' }}</span>
            <span class="label">
              {{ x.label }}
              <small v-if="x.kind === 'line' && count(x)">{{ t('goalkeeper.goal.points', count(x)) }}</small>
              <small v-else-if="!x.required && !placed(x)">{{ t('football.optional') }}</small>
              <small v-if="outOf(x)">{{ t('goalkeeper.goal.outside') }}</small>
            </span>
            <button v-if="placed(x)" class="btn ghost sm" :title="t('football.remove')" @click.stop="clear(x)">
              ×
            </button>
          </li>
        </ol>
        <p v-if="active" class="notice">
          {{
            t(
              targets.find((x) => x.key === active)?.kind === 'line'
                ? 'goalkeeper.goal.clickLine'
                : 'goalkeeper.goal.clickMark',
            )
          }}
        </p>
        <p v-if="fitError" class="notice warn">{{ fitError }}</p>
        <div v-else-if="fit" class="fit" :class="quality">
          <b>{{ t(`goalkeeper.goal.quality.${quality}`) }}</b>
          <small>
            {{ t('goalkeeper.goal.gap', { px: number(fit.rms_px, 1) }) }} ·
            {{
              t(fit.camera.behind_m >= 0 ? 'goalkeeper.goal.cameraBehind' : 'goalkeeper.goal.cameraFront', {
                far: metres(Math.abs(fit.camera.behind_m)),
                high: metres(fit.camera.height_m),
              })
            }}
          </small>
          <small>{{ t('goalkeeper.goal.check') }}</small>
        </div>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.big {
  gap: 16px;
}
.tight {
  gap: 3px;
}
.gains {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 4px;
  font-size: 14px;
  color: var(--muted);
}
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
.go {
  color: var(--accent);
  font-weight: 600;
  font-size: 14px;
}
.marker {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1fr) 320px;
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
  background: #1b2731; /* the margin around the picture, as on the court step */
  user-select: none;
}
.picture.aiming {
  cursor: crosshair;
}
.tools {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--muted);
}
.picture svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
.edge {
  fill: none;
  stroke: rgba(255, 255, 255, 0.6);
  stroke-width: 1;
  vector-effect: non-scaling-stroke;
}
.drawn path {
  fill: none;
  vector-effect: non-scaling-stroke;
}
.drawn .ground {
  stroke: rgba(92, 242, 166, 0.55);
  stroke-width: 1;
}
.drawn .frame {
  stroke: #ff5a5f;
  stroke-width: 2.5;
}
.click circle {
  fill: rgba(79, 216, 255, 0.15);
  stroke: var(--accent);
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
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
.loupe {
  position: absolute;
  width: 150px;
  height: 150px;
  border-radius: 50%;
  border: 2px solid var(--accent);
  background-repeat: no-repeat;
  background-color: #000;
  pointer-events: none;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.6);
}
.loupe i {
  position: absolute;
  left: 50%;
  top: 50%;
  width: 14px;
  height: 14px;
  margin: -7px 0 0 -7px;
  border: 1px solid #fff;
  border-radius: 50%;
}
.targets {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 4px;
}
.targets li {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px;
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
</style>
