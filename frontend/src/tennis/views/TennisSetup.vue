<script setup lang="ts">
// Preparing a tennis analysis: the part of the video to analyse, the court's four corners on a picture (put on
// the painted lines by the server), who plays, the match format and the score when the video starts.
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import { apply, homography } from '../../lib/court'
import '../tennis.css'
import {
  racketApi,
  clock,
  DEFAULT_HUD,
  LEVELS,
  type Hand,
  type Job,
  type Point,
  type Settings,
  type Side,
} from '../lib/api'
import { court } from '../lib/court'
import { usePadel } from '../lib/sport'
import PadelHud from '../components/PadelHud.vue'
import PlayersAtStart from '../components/PlayersAtStart.vue'
import type { HudOptions } from '../lib/api'
const padel = usePadel()
const design = ref<HudOptions>({
  lang: 'fr',
  corner: 'BL',
  accent: '#36e4bd',
  scoreboard: true,
  trail: true,
  bounces: true,
  shots: true,
})
const marks = computed(() =>
  locale.value === 'fr'
    ? [
        'ligne de service proche · gauche',
        'ligne proche · droite',
        'ligne de service opposée · droite',
        'ligne opposée · gauche',
      ]
    : ['near service line · left', 'near line · right', 'far service line · right', 'far line · left'],
)
const hint = computed(() =>
  locale.value === 'fr'
    ? 'Place les quatre extrémités des deux lignes de service, au pied des vitres latérales. Évite les ralentis et vérifie le score après chaque coupe.'
    : 'Mark both ends of each service line at the side walls. Skip slow motion and check the score after cuts.',
)
const api = racketApi(padel)
const { CORNERS, lines } = court(padel)

const { t, locale } = useI18n()
const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const job = ref<Job | null>(null)
const error = ref('')
const busy = ref(false)
const time = ref(1)
const img = ref({ w: 1920, h: 1080 })
const corners = ref<Point[]>([])
const cornersT = ref<number | null>(null) // the picture they were placed on: a camera that turns is followed from it
const snapping = ref(false)
const snapNote = ref('')

const form = reactive({
  mode: (padel ? 'doubles' : 'singles') as 'singles' | 'doubles',
  nameA: '',
  nameB: '',
  near: '' as '' | Side,
  format: 1,
  sets: [0, 0] as [number, number],
  games: [0, 0] as [number, number],
  points: [0, 0] as [number, number],
  server: '' as '' | Side,
  level: 'club' as Settings['level'],
  handA: '' as '' | Hand,
  handB: '' as '' | Hand,
  trimOn: false,
  start: 0,
  end: 0,
})

const duration = computed(() => job.value?.meta?.duration_s || 0)
const frameUrl = computed(() => (job.value ? api.frameUrl(id.value, time.value) : ''))

onMounted(async () => {
  try {
    job.value = await api.job(id.value)
    img.value = { w: job.value.meta.width, h: job.value.meta.height }
    form.end = duration.value
    time.value = Math.min(5, duration.value / 2)
    const s = job.value.settings || job.value.cancelled_settings
    if (s) {
      corners.value = s.corners
      cornersT.value = s.corners_t ?? null
      if (cornersT.value !== null) time.value = cornersT.value
      if (padel && s.hud) Object.assign(design.value, s.hud)
      form.mode = padel ? 'doubles' : s.mode
      form.nameA = s.names?.[0] || ''
      form.nameB = s.names?.[1] || ''
      form.near = s.near_at_start || ''
      form.format = s.format || 1
      form.sets = [...(s.score_start?.sets || [0, 0])] as [number, number]
      form.games = [...(s.score_start?.games || [0, 0])] as [number, number]
      form.points = [...(s.score_start?.points || [0, 0])] as [number, number]
      form.server = s.score_start?.server || ''
      form.level = s.level || 'club'
      form.handA = s.hands?.A || ''
      form.handB = s.hands?.B || ''
      if (s.trim) {
        form.trimOn = true
        form.start = s.trim[0]
        form.end = s.trim[1]
      }
    }
  } catch (e) {
    error.value = (e as Error).message
  }
})

// ------------------------------------------------------------ corners
const svg = ref<SVGSVGElement | null>(null)
const dragging = ref<number | null>(null)

function toImage(ev: PointerEvent): Point {
  const r = svg.value!.getBoundingClientRect()
  return [((ev.clientX - r.left) / r.width) * img.value.w, ((ev.clientY - r.top) / r.height) * img.value.h]
}
function down(ev: PointerEvent) {
  if (corners.value.length < 4) {
    corners.value = [...corners.value, toImage(ev)]
    cornersT.value = time.value
    snapNote.value = ''
  }
}
function grab(i: number, ev: PointerEvent) {
  dragging.value = i
  ;(ev.target as Element).setPointerCapture(ev.pointerId)
  ev.stopPropagation()
}
function move(ev: PointerEvent) {
  if (dragging.value === null) return
  const c = [...corners.value]
  c[dragging.value] = toImage(ev)
  corners.value = c
  cornersT.value = time.value
}
function up() {
  dragging.value = null
}
function clearCorners() {
  corners.value = []
  snapNote.value = ''
}
async function snap() {
  if (corners.value.length !== 4) return
  snapping.value = true
  try {
    const got = await api.snap(id.value, corners.value, time.value)
    corners.value = got.corners
    cornersT.value = time.value
    snapNote.value =
      got.how === 'lines' ? t('tennis.setup.snapLines', { px: got.error_px?.toFixed(1) }) : t('tennis.setup.snapRough')
  } catch (e) {
    snapNote.value = (e as Error).message
  } finally {
    snapping.value = false
  }
}

const H = computed(() => (corners.value.length === 4 ? homography(CORNERS, corners.value) : null))
const drawn = computed(() => {
  const h = H.value
  if (!h) return []
  return lines().map((l) => {
    const a = apply(h, l.a)
    const b = apply(h, l.b)
    return { a, b, net: !!l.net }
  })
})
const LABELS = computed(() =>
  padel ? marks.value : [t('tennis.setup.c1'), t('tennis.setup.c2'), t('tennis.setup.c3'), t('tennis.setup.c4')],
)
const nextCorner = computed(() => (corners.value.length < 4 ? LABELS.value[corners.value.length] : ''))

watch(
  () => form.trimOn,
  (on) => {
    if (on && form.end <= form.start) form.end = duration.value
  },
)

// ------------------------------------------------------------ the players at the start
/** their names are written under their pictures: not asked for in words */
const shown = ref(true)
const lookAt = computed(() =>
  corners.value.length === 4 && !snapping.value && dragging.value === null
    ? {
        corners: corners.value,
        corners_t: cornersT.value ?? 0,
        start: form.trimOn ? Number(form.start) || 0 : 0,
        end: form.trimOn ? Number(form.end) || null : null,
        mode: padel ? ('doubles' as const) : form.mode,
      }
    : null,
)

// ---------------------------------------------------------------- start
const ready = computed(() => corners.value.length === 4 && !busy.value)
async function start() {
  if (!job.value) return
  busy.value = true
  error.value = ''
  const settings: Settings = {
    corners: corners.value,
    corners_t: cornersT.value,
    mode: padel ? 'doubles' : form.mode,
    names: [form.nameA.trim(), form.nameB.trim()],
    near_at_start: form.near,
    format: form.format,
    score_start: { sets: form.sets, games: form.games, points: form.points, server: form.server || null },
    level: form.level,
    hands: { ...(form.handA && { A: form.handA }), ...(form.handB && { B: form.handB }) },
    trim: form.trimOn ? [form.start, form.end] : null,
    init_time: form.trimOn ? 0 : 0,
    focal: null,
    point_overrides: {},
    hud: {
      ...DEFAULT_HUD,
      ...(padel ? design.value : job.value.settings?.hud || {}),
      lang: locale.value === 'en' ? 'en' : 'fr',
    },
  }
  try {
    await api.start(id.value, settings)
    router.push({ name: padel ? 'padel-job' : 'tennis-job', params: { id: id.value } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
const POINTS = ['0', '15', '30', '40', 'AD']
</script>

<template>
  <main class="container tn wide">
    <RouterLink :to="{ name: padel ? 'padel-home' : 'tennis-home' }" class="muted small"
      >← {{ t('tennis.back') }}</RouterLink
    >
    <h1>{{ t('tennis.setup.title') }}</h1>
    <p v-if="error" class="error-box">{{ error }}</p>
    <div v-if="job" class="layout">
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ padel ? (locale === 'fr' ? 'Piste de padel' : 'Padel court') : t('tennis.setup.court') }}</h2>
            <small>{{
              nextCorner
                ? t('tennis.setup.click', { corner: nextCorner })
                : t(padel ? 'tennis.setup.dragPadel' : 'tennis.setup.drag')
            }}</small>
          </div>
          <div class="row">
            <button class="btn sm" :disabled="corners.length !== 4 || snapping" v-if="!padel" @click="snap">
              {{ snapping ? t('tennis.setup.snapping') : t('tennis.setup.snap') }}
            </button>
            <button class="btn sm ghost" :disabled="!corners.length" @click="clearCorners">
              {{ t('tennis.setup.clear') }}
            </button>
          </div>
        </header>
        <div class="frame">
          <img :src="frameUrl" alt="" draggable="false" />
          <svg
            ref="svg"
            :viewBox="`0 0 ${img.w} ${img.h}`"
            preserveAspectRatio="none"
            @pointerdown="down"
            @pointermove="move"
            @pointerup="up"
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
            <g v-for="(c, i) in corners" :key="i" class="corner" @pointerdown="grab(i, $event)">
              <circle :cx="c[0]" :cy="c[1]" :r="img.h / 70" />
              <text :x="c[0]" :y="c[1] - img.h / 45" text-anchor="middle">{{ i + 1 }}</text>
            </g>
          </svg>
        </div>
        <small v-if="snapNote">{{ snapNote }}</small>
        <div class="row">
          <input v-model.number="time" type="range" min="0" :max="duration" step="0.1" class="grow" />
          <span class="mono">{{ clock(time) }}</span>
        </div>
        <small>{{ padel ? hint : t('tennis.setup.cornersHelp') }}</small>
      </section>

      <section class="panel">
        <fieldset>
          <legend>{{ t('tennis.setup.part') }}</legend>
          <label class="check"><input v-model="form.trimOn" type="checkbox" /> {{ t('tennis.setup.trim') }}</label>
          <div v-if="form.trimOn" class="two">
            <label class="field">
              {{ t('tennis.setup.from') }}
              <span class="row">
                <input v-model.number="form.start" type="number" min="0" :max="duration" step="0.1" />
                <button class="btn sm ghost" @click="form.start = time">{{ t('tennis.setup.here') }}</button>
              </span>
            </label>
            <label class="field">
              {{ t('tennis.setup.to') }}
              <span class="row">
                <input v-model.number="form.end" type="number" min="0" :max="duration" step="0.1" />
                <button class="btn sm ghost" @click="form.end = time">{{ t('tennis.setup.here') }}</button>
              </span>
            </label>
          </div>
        </fieldset>

        <fieldset>
          <legend>{{ t('tennis.setup.players') }}</legend>
          <label class="field">
            {{ t('tennis.setup.mode') }}
            <select :disabled="padel" v-model="form.mode">
              <option value="singles">{{ t('tennis.setup.singles') }}</option>
              <option value="doubles">{{ t('tennis.setup.doubles') }}</option>
            </select>
          </label>
          <PlayersAtStart
            :id="id"
            v-model:name-a="form.nameA"
            v-model:name-b="form.nameB"
            v-model:near="form.near"
            v-model:shown="shown"
            :padel="padel"
            :at="lookAt"
            :width="img.w"
            :height="img.h"
          />
          <div class="two">
            <template v-if="!shown">
              <label class="field">{{ t('tennis.setup.nameA') }}<input v-model="form.nameA" maxlength="40" /></label>
              <label class="field">{{ t('tennis.setup.nameB') }}<input v-model="form.nameB" maxlength="40" /></label>
            </template>
            <label class="field">
              {{ t('tennis.setup.handA') }}
              <select v-model="form.handA">
                <option value="">{{ t('tennis.setup.handAuto') }}</option>
                <option value="right">{{ t('tennis.setup.right') }}</option>
                <option value="left">{{ t('tennis.setup.left') }}</option>
              </select>
            </label>
            <label class="field">
              {{ t('tennis.setup.handB') }}
              <select v-model="form.handB">
                <option value="">{{ t('tennis.setup.handAuto') }}</option>
                <option value="right">{{ t('tennis.setup.right') }}</option>
                <option value="left">{{ t('tennis.setup.left') }}</option>
              </select>
            </label>
          </div>
          <label v-if="!shown" class="field">
            {{ t('tennis.setup.near') }}
            <select v-model="form.near">
              <option value="">{{ t('tennis.setup.nearAuto') }}</option>
              <option value="A">{{ form.nameA || 'A' }}</option>
              <option value="B">{{ form.nameB || 'B' }}</option>
            </select>
          </label>
          <label class="field">
            {{ t('tennis.setup.level') }}
            <select v-model="form.level">
              <option v-for="l in LEVELS" :key="l" :value="l">{{ t(`tennis.levels.${l}`) }}</option>
            </select>
          </label>
        </fieldset>

        <fieldset>
          <legend>{{ t('tennis.setup.score') }}</legend>
          <label class="field">
            {{ t('tennis.setup.format') }}
            <select v-model.number="form.format">
              <option v-for="n in 7" :key="n" :value="n">{{ t(`tennis.formats.f${n}`) }}</option>
            </select>
          </label>
          <small>{{ t('tennis.setup.scoreHelp') }}</small>
          <table class="score">
            <thead>
              <tr>
                <th></th>
                <th>{{ t('tennis.setup.sets') }}</th>
                <th>{{ t('tennis.setup.games') }}</th>
                <th>{{ t('tennis.setup.points') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(s, k) in [0, 1]" :key="k">
                <th>{{ (k === 0 ? form.nameA : form.nameB) || ['A', 'B'][k] }}</th>
                <td><input v-model.number="form.sets[s]" type="number" min="0" max="3" /></td>
                <td><input v-model.number="form.games[s]" type="number" min="0" max="7" /></td>
                <td>
                  <select v-model.number="form.points[s]">
                    <option v-for="(p, v) in POINTS" :key="v" :value="v">{{ p }}</option>
                  </select>
                </td>
              </tr>
            </tbody>
          </table>
          <label class="field">
            {{ t('tennis.setup.server') }}
            <select v-model="form.server">
              <option value="">{{ t('tennis.setup.serverAuto') }}</option>
              <option value="A">{{ form.nameA || 'A' }}</option>
              <option value="B">{{ form.nameB || 'B' }}</option>
            </select>
          </label>
        </fieldset>

        <PadelHud v-if="padel" v-model="design" :image="frameUrl" :names="[form.nameA, form.nameB]" />
        <button class="btn primary" :disabled="!ready" @click="start">
          {{ busy ? t('tennis.setup.starting') : t('tennis.setup.start') }}
        </button>
        <small v-if="corners.length !== 4">{{ t('tennis.setup.needCorners') }}</small>
      </section>
    </div>
  </main>
</template>

<style scoped>
.layout {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 2fr) minmax(300px, 1fr);
  align-items: start;
}
@media (max-width: 980px) {
  .layout {
    grid-template-columns: 1fr;
  }
}
.frame {
  position: relative;
  width: 100%;
  background: #000;
  border-radius: var(--radius);
  overflow: hidden;
}
.frame img {
  display: block;
  width: 100%;
  height: auto;
  user-select: none;
}
.frame svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  touch-action: none;
}
.paint {
  stroke: #ffe14d;
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
}
.net {
  stroke: #ff8a4d;
  stroke-width: 2;
  stroke-dasharray: 6 4;
  vector-effect: non-scaling-stroke;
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
.corner text {
  fill: #fff;
  font-size: 28px;
  font-weight: 700;
  paint-order: stroke;
  stroke: #000;
  stroke-width: 4px;
}
.grow {
  flex: 1;
}
.mono {
  font-variant-numeric: tabular-nums;
}
.check {
  display: flex;
  gap: 8px;
  align-items: center;
}
.score input,
.score select {
  width: 64px;
}
</style>
