<script setup lang="ts">
// Preparing a table tennis analysis, in two steps: the part of the video to analyse, the table's four corners on a
// picture (found by the server and confirmed, or placed by hand and put on its edges; it also says which end is which),
// who plays, the format and the score at the start; then the HUD of the video, seen on it. The analysis can be started
// from either.
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import '../table-tennis.css'
import HudDesigner from '../components/HudDesigner.vue'
import HudPreview from '../components/HudPreview.vue'
import MatchFields from '../components/MatchFields.vue'
import PlayerFaces from '../components/PlayerFaces.vue'
import TableCorners from '../components/TableCorners.vue'
import { api, clock, hudStore, type Confidence, type Job, type Point } from '../lib/api'
import { useFaces } from '../lib/faces'
import { useTableSearch } from '../lib/find'
import { toForm, toSaid } from '../lib/form'
import { withDefaults, type HudOptions, type Scene } from '../lib/hud'

const { t, locale } = useI18n()
const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const job = ref<Job | null>(null)
const error = ref('')
const busy = ref(false)
const time = ref(1)
const corners = ref<Point[]>([])
/** the server put them in its order: the table can be drawn over the picture, its ends named */
const ordered = ref(false)
/** the picture they were placed on: a camera that moves is followed from it */
const cornersT = ref<number | null>(null)
const snapping = ref(false)
const snapNote = ref('')
const form = ref(toForm(null))
const trim = reactive({ on: false, start: 0, end: 0 })
const duration = computed(() => job.value?.meta?.duration_s || 0)
const frameUrl = computed(() => (job.value ? api.frameUrl(id.value, time.value) : ''))
const siteLang = () => (locale.value === 'en' ? 'en' : 'fr')
const hud = ref(withDefaults(null, siteLang()))
watch(siteLang, (lang, before) => {
  if (hud.value.lang === before) hud.value = { ...hud.value, lang }
})
const scene = ref<Scene>('rally')
/** the picture the HUD is shown on: the one the corners were placed on, until another is chosen */
const lookAt = ref<number | null>(null)
const hudT = computed(() => lookAt.value ?? cornersT.value ?? time.value)

/** the table looked for by itself; what is found waits for a yes */
const search = useTableSearch(
  () => id.value,
  (table) => {
    time.value = table.t
    cornersT.value = table.t
    corners.value = table.corners
    ordered.value = true
    confidence.value = table.confidence
    close.value = true
  },
)
/** the table shown large */
const close = ref(false)
const confidence = ref<Confidence>('medium')
const { state: looking, at: lookedAt, of: toLookAt, more } = search
onBeforeUnmount(search.stop)
function searchAgain() {
  clear()
  void search.start(time.value, duration.value)
}
function searchElsewhere() {
  clear()
  void search.next()
}
const asking = computed(() => looking.value === 'searching' || looking.value === 'found')
/** the panel above the picture keeps its height once the question is answered: the picture must not move under a corner
 *  that is being dragged, or between two clicks */
const answer = ref<HTMLElement | null>(null)
const held = ref(0)
watch(asking, (on) => {
  if (!on) held.value = answer.value?.offsetHeight ?? 0
})
const said = computed(() => {
  if (looking.value === 'searching') return t('tt.setup.searching', { n: lookedAt.value, of: toLookAt.value })
  if (looking.value === 'found') return t(`tt.setup.found.${confidence.value}`)
  if (corners.value.length === 4) return t('tt.setup.drag')
  const click = t('tt.setup.click', { n: corners.value.length })
  return looking.value === 'none' && !corners.value.length ? `${t('tt.setup.notFound')} ${click}` : click
})

onMounted(async () => {
  try {
    job.value = await api.job(id.value)
    trim.end = duration.value
    time.value = Math.min(5, duration.value / 2)
    const s = job.value.settings || job.value.cancelled_settings
    if (!s) {
      void search.start(time.value, duration.value)
      return
    }
    corners.value = s.corners
    cornersT.value = s.corners_t ?? null
    if (cornersT.value !== null) time.value = cornersT.value
    form.value = toForm(s)
    hud.value = withDefaults(s.hud, hud.value.lang)
    if (s.trim) Object.assign(trim, { on: true, start: s.trim[0], end: s.trim[1] })
    void snap(true)
  } catch (e) {
    error.value = (e as Error).message
  }
})
watch(
  () => trim.on,
  (on) => {
    if (on && trim.end <= trim.start) trim.end = duration.value
  },
)

function moved() {
  search.stop() // a corner placed or moved by hand: the table is the user's
  cornersT.value = time.value
  lookAt.value = null
  snapNote.value = ''
}
function clear() {
  search.stop()
  close.value = false
  corners.value = []
  ordered.value = false
  snapNote.value = ''
}
/** the corners on the edges of the table, in the engine's order; `quiet`: only the order (corners placed before) */
async function snap(quiet = false) {
  if (corners.value.length !== 4) return
  snapping.value = true
  try {
    const got = await api.snap(id.value, corners.value, time.value)
    corners.value = got.corners
    ordered.value = true
    if (!quiet) {
      cornersT.value = time.value
      snapNote.value =
        got.how === 'lines' ? t('tt.setup.snapLines', { px: got.error_px?.toFixed(1) }) : t('tt.setup.snapRough')
    }
  } catch (e) {
    snapNote.value = (e as Error).message
  } finally {
    snapping.value = false
  }
}
const middle = (a: Point, b: Point): Point => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
const ends = computed(() => {
  const c = corners.value
  if (c.length !== 4) return []
  const at = form.value.end === '' ? null : form.value.end === 'A' ? 0 : 1
  return [middle(c[0], c[1]), middle(c[2], c[3])].map((p, k) => {
    const side = at === null ? null : k === 0 ? at : 1 - at
    const name = side === null ? '' : form.value.names[side] || ['A', 'B'][side]
    return { at: p, side, name: [t('tt.setup.side', { n: k + 1 }), name].filter(Boolean).join(' · ') }
  })
})

/** four corners that the user placed or confirmed */
const placed = computed(() => corners.value.length === 4 && looking.value !== 'found')
const ready = computed(() => placed.value && !busy.value && !snapping.value)

/** the two players at the start, looked for once the table is known: the names go under their faces */
const faces = useFaces(
  () => id.value,
  () => {
    if (form.value.end) return
    form.value.end = 'A' // the first name goes under the first face
    endFromFaces = true
  },
)
let endFromFaces = false
const { state: facing, seen: facesSeen, turning } = faces
const inWords = computed(() => facing.value === 'none' || facing.value === 'off')
watch(inWords, (on) => {
  if (on && endFromFaces) form.value.end = ''
  endFromFaces = false
})
const around = computed(() => {
  if (!placed.value || !ordered.value || snapping.value || !job.value) return ''
  const [start, end] = trim.on ? [Number(trim.start) || 0, Number(trim.end) || null] : [0, null]
  return JSON.stringify({ corners: corners.value, corners_t: cornersT.value ?? 0, start, end })
})
let soon: number | undefined
watch(around, (now) => {
  clearTimeout(soon)
  if (!placed.value) faces.wait()
  else if (now) soon = window.setTimeout(() => faces.start(JSON.parse(now)), 500) // a corner being dragged, a time typed
})
onBeforeUnmount(() => {
  clearTimeout(soon)
  faces.stop()
})

// the step is in the address: the browser's back button returns to the table, not to the home page
const STEPS = ['match', 'hud'] as const
type Step = (typeof STEPS)[number]
const step = computed<Step>(() => (route.query.step === 'hud' && placed.value ? 'hud' : 'match'))
const go = (to: Step) => router.push({ query: to === 'hud' ? { step: 'hud' } : {} })
/** what the preview of the HUD depends on besides the HUD */
const about = computed(() => {
  const { names, games_to_win, points } = toSaid(form.value)
  return { corners: corners.value, t: hudT.value, names, games_to_win, points }
})
const draw = (look: HudOptions, moment: Scene, signal: AbortSignal) =>
  api.hudSample(id.value, { ...about.value, hud: look, scene: moment }, signal)

async function start() {
  if (!job.value) return
  busy.value = true
  error.value = ''
  try {
    await api.start(id.value, {
      ...toSaid(form.value),
      corners: corners.value,
      corners_t: cornersT.value,
      trim: trim.on ? [trim.start, trim.end] : null,
      point_overrides: {},
      hud: hud.value,
    })
    router.push({ name: 'table-tennis-job', params: { id: id.value } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="container tt wide">
    <RouterLink :to="{ name: 'table-tennis-home' }" class="muted small">← {{ t('tt.back') }}</RouterLink>
    <h1>{{ t('tt.setup.title') }}</h1>
    <p v-if="error" class="error-box">{{ error }}</p>
    <ol v-if="job" class="stepper">
      <li v-for="(s, k) in STEPS" :key="s">
        <button
          :class="{ on: step === s, done: s === 'match' && step === 'hud' }"
          :disabled="s === 'hud' && !ready"
          :aria-current="step === s ? 'step' : undefined"
          @click="go(s)"
        >
          <span class="num">{{ s === 'match' && step === 'hud' ? '✓' : k + 1 }}</span>
          {{ t(`tt.setup.steps.${s}`) }}
        </button>
      </li>
    </ol>
    <section v-if="job && step === 'hud'" class="panel">
      <small>{{ t('tt.hud.intro') }}</small>
      <div class="studio">
        <div class="stack">
          <HudPreview
            v-model:scene="scene"
            :hud="hud"
            :about="about"
            :draw="draw"
            :width="job.meta.width"
            :height="job.meta.height"
            :note="t('tt.hud.previewNote')"
          />
          <label class="row moment">
            <span class="mono">{{ t('tt.setup.frame', { t: clock(hudT) }) }}</span>
            <input
              type="range"
              min="0"
              :max="duration"
              step="0.1"
              :value="hudT"
              @change="lookAt = Number(($event.target as HTMLInputElement).value)"
            />
          </label>
        </div>
        <div class="stack big">
          <HudDesigner v-model="hud" v-model:scene="scene" :names="form.names" :store="hudStore" />
          <div class="row ahead">
            <button class="btn" @click="go('match')">{{ t('tt.setup.back') }}</button>
            <button class="btn primary" :disabled="!ready" @click="start">
              {{ busy ? t('tt.setup.starting') : t('tt.setup.start') }}
            </button>
          </div>
        </div>
      </div>
    </section>
    <div v-else-if="job" class="layout">
      <section class="panel">
        <header>
          <h2>{{ t('tt.setup.table') }}</h2>
          <div class="row">
            <button class="btn sm" :disabled="looking === 'searching' || snapping" @click="searchAgain">
              {{ t('tt.setup.search') }}
            </button>
            <button class="btn sm" :disabled="corners.length !== 4" :aria-pressed="close" @click="close = !close">
              {{ t(close ? 'tt.setup.whole' : 'tt.setup.close') }}
            </button>
            <button class="btn sm" :disabled="corners.length !== 4 || snapping" @click="snap()">
              {{ snapping ? t('tt.setup.snapping') : t('tt.setup.snap') }}
            </button>
            <button class="btn sm ghost" :disabled="!corners.length" @click="clear">{{ t('tt.setup.clear') }}</button>
          </div>
        </header>
        <!-- laid out the same while the table is looked for: no button comes under the pointer when it is found -->
        <div
          ref="answer"
          class="answer"
          :class="looking === 'found' ? confidence : ''"
          :style="{ minHeight: `${held}px` }"
        >
          <div class="stack tight" role="status">
            <span v-if="asking" class="trust" :class="[confidence, { unknown: looking === 'searching' }]">
              <i v-for="k in 3" :key="k" :class="{ on: k <= (confidence === 'high' ? 3 : 2) }" aria-hidden="true" />
              {{ t(`tt.setup.confidence.${confidence}`) }}
            </span>
            <p>{{ said }}</p>
          </div>
          <div v-if="asking" class="row">
            <button class="btn primary" :disabled="looking !== 'found'" @click="search.stop()">
              {{ t('tt.setup.confirm') }}
            </button>
            <button class="btn" :disabled="looking !== 'found' || !more" @click="searchElsewhere">
              {{ t('tt.setup.elsewhere') }}
            </button>
            <button class="btn" @click="clear">{{ t('tt.setup.byHand') }}</button>
          </div>
        </div>
        <TableCorners
          v-model="corners"
          :width="job.meta.width"
          :height="job.meta.height"
          :locked="snapping"
          :ordered="ordered"
          :close="close"
          :ends="ends"
          @moved="moved"
          @placed="snap()"
        >
          <img :src="frameUrl" alt="" draggable="false" />
        </TableCorners>
        <small v-if="snapNote" role="status">{{ snapNote }}</small>
        <div class="row moment">
          <input v-model.number="time" type="range" min="0" :max="duration" step="0.1" />
          <span class="mono">{{ clock(time) }}</span>
        </div>
        <small>{{ t('tt.setup.cornersHelp') }}</small>
      </section>

      <section class="panel">
        <fieldset>
          <legend>{{ t('tt.setup.part') }}</legend>
          <label class="check"><input v-model="trim.on" type="checkbox" /> {{ t('tt.setup.trim') }}</label>
          <div v-if="trim.on" class="two">
            <label v-for="k in ['start', 'end'] as const" :key="k" class="field">
              {{ t(k === 'start' ? 'tt.setup.from' : 'tt.setup.to') }}
              <span class="row">
                <input v-model.number="trim[k]" type="number" min="0" :max="duration" step="0.1" />
                <button class="btn sm ghost" @click="trim[k] = time">{{ t('tt.setup.here') }}</button>
              </span>
            </label>
          </div>
        </fieldset>
        <MatchFields v-model="form">
          <template v-if="!inWords" #players>
            <PlayerFaces
              :id="id"
              v-model="form"
              :state="facing"
              :seen="facesSeen"
              :turning="turning"
              :width="job.meta.width"
              :height="job.meta.height"
              @next="faces.next()"
              @without="faces.without()"
            />
          </template>
          <template #end>
            <div class="row">
              <button type="button" class="btn sm ghost" :disabled="!placed" @click="faces.again()">
                {{ t('tt.faces.again') }}
              </button>
            </div>
          </template>
        </MatchFields>
        <div class="row ahead">
          <button class="btn" :disabled="!ready" @click="start">
            {{ busy ? t('tt.setup.starting') : t('tt.setup.start') }}
          </button>
          <button class="btn primary" :disabled="!ready" @click="go('hud')">{{ t('tt.setup.toHud') }} →</button>
        </div>
        <small v-if="!placed">{{ t(corners.length === 4 ? 'tt.setup.needConfirm' : 'tt.setup.needCorners') }}</small>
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
.answer {
  display: grid;
  align-content: center;
  box-sizing: border-box;
  gap: 10px;
  padding: 10px 12px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
}
.answer.high {
  border-color: var(--accent-2);
}
.answer.medium {
  border-color: var(--orange);
}
.trust {
  display: flex;
  align-items: center;
  gap: 4px;
  font-weight: 600;
  color: var(--accent-2);
}
.trust.medium {
  color: var(--orange);
}
.trust i {
  width: 14px;
  height: 6px;
  border-radius: 3px;
  background: var(--line);
}
.trust i.on {
  background: currentColor;
}
.trust i:last-of-type {
  margin-right: 4px;
}
.trust.unknown {
  visibility: hidden;
}
.moment input {
  flex: 1;
}
.ahead .btn {
  flex: 1 1 auto;
}
.stepper {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.stepper button {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--muted);
  font: inherit;
  font-weight: 600;
  text-align: left;
  cursor: pointer;
}
.stepper button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.stepper .num {
  flex: none;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  border: 1px solid currentColor;
  font-size: 13px;
}
.stepper .on {
  color: var(--text);
  border-color: var(--accent);
  box-shadow: inset 0 -2px 0 var(--accent);
}
.stepper .on .num {
  background: var(--accent);
  border-color: var(--accent);
  color: #04121c;
}
.stepper .done {
  color: var(--accent-2);
}
.mono {
  font-variant-numeric: tabular-nums;
}
.check {
  display: flex;
  gap: 8px;
  align-items: center;
}
</style>
