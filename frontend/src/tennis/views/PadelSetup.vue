<script setup lang="ts">
// Preparing a padel analysis, in the two steps of table tennis: the part of the video to analyse, the court (the ends of
// its two service lines, found by the server and confirmed, or placed by hand), the four players, the format and the
// score at the start; then the HUD of the video, seen on it. The analysis can be started from either.
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import HudDesigner from '../../table-tennis/components/HudDesigner.vue'
import HudPreview from '../../table-tennis/components/HudPreview.vue'
import type { Confidence } from '../../table-tennis/lib/api'
import { useTableSearch } from '../../table-tennis/lib/find'
import { withDefaults, type HudOptions, type Scene } from '../../table-tennis/lib/hud'
import '../../table-tennis/table-tennis.css'
import '../tennis.css'
import CourtCorners from '../components/CourtCorners.vue'
import FourNames from '../components/FourNames.vue'
import PlayersAtStart from '../components/PlayersAtStart.vue'
import {
  clock,
  LEVELS,
  padelApi,
  padelHudStore,
  racketApi,
  type Job,
  type Point,
  type Settings,
  type Side,
} from '../lib/api'
import { fromFour, pairName, toFour } from '../lib/four'
import { PADEL_HUD } from '../lib/hud'

const api = racketApi(true)
const { t, locale } = useI18n()
const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const job = ref<Job | null>(null)
const error = ref('')
const busy = ref(false)
const time = ref(1)
const duration = computed(() => job.value?.meta?.duration_s || 0)
const frameUrl = computed(() => (job.value ? api.frameUrl(id.value, time.value) : ''))
const corners = ref<Point[]>([])
/** the picture they were placed on: a camera that turns is followed from it */
const cornersT = ref<number | null>(null)
const trim = reactive({ on: false, start: 0, end: 0 })
const SIDES = ['A', 'B'] as const
const POINTS = ['0', '15', '30', '40', 'AD']
const form = reactive({
  four: toFour(),
  near: '' as '' | Side,
  format: 1,
  sets: [0, 0],
  games: [0, 0],
  points: [0, 0],
  server: '' as '' | Side,
  level: 'club' as Settings['level'],
  /** the engine does not tell the hands of the four apart: right-handed unless said of a pair */
  lefties: { A: false, B: false },
})
const nameOf = (k: number) => pairName(form.four[k]) || SIDES[k]
const siteLang = () => (locale.value === 'en' ? 'en' : 'fr')
const hud = ref(PADEL_HUD.defaults(siteLang()))
watch(siteLang, (lang, before) => {
  if (hud.value.lang === before) hud.value = { ...hud.value, lang }
})

// ---------------------------------------------------------------- the court
/** looked for by itself; what is found waits for a yes */
const confidence = ref<Confidence>('medium')
const search = useTableSearch(
  () => id.value,
  (court) => {
    time.value = court.t
    cornersT.value = court.t
    corners.value = court.corners
    confidence.value = court.confidence
  },
  padelApi.findCourt,
)
const { state: looking, at: lookedAt, of: toLookAt, more } = search
onBeforeUnmount(search.stop)
function searchAgain() {
  clear()
  void search.start(time.value)
}
function searchElsewhere() {
  clear()
  void search.next()
}
function clear() {
  search.stop()
  corners.value = []
}
function moved() {
  search.stop() // a mark placed or moved by hand: the court is the user's
  cornersT.value = time.value
  lookAt.value = null
}
const asking = computed(() => looking.value === 'searching' || looking.value === 'found')
/** the panel above the picture keeps its height once the question is answered: the picture must not move under a mark
 *  that is being dragged */
const answer = ref<HTMLElement | null>(null)
const held = ref(0)
watch(asking, (on) => {
  if (!on) held.value = answer.value?.offsetHeight ?? 0
})
const said = computed(() => {
  if (looking.value === 'searching') return t('tennis.padel.searching', { n: lookedAt.value, of: toLookAt.value })
  if (looking.value === 'found') return t(`tennis.padel.found.${confidence.value}`)
  if (corners.value.length === 4) return t('tennis.padel.drag')
  const click = t('tennis.padel.click', { corner: t(`tennis.padel.c${corners.value.length + 1}`) })
  return looking.value === 'none' && !corners.value.length ? `${t('tennis.padel.notFound')} ${click}` : click
})
/** four marks that the user placed or confirmed */
const placed = computed(() => corners.value.length === 4 && looking.value !== 'found')
const ready = computed(() => placed.value && !busy.value)

// ------------------------------------------------------------ the players at the start
/** their names are written under their pictures: not asked for in words */
const shown = ref(true)
const startAt = computed(() =>
  placed.value
    ? {
        corners: corners.value,
        corners_t: cornersT.value ?? 0,
        start: trim.on ? Number(trim.start) || 0 : 0,
        end: trim.on ? Number(trim.end) || null : null,
        mode: 'doubles' as const,
      }
    : null,
)
const PLACES = [
  ['left', 0],
  ['right', 1],
] as const

onMounted(async () => {
  try {
    job.value = await api.job(id.value)
    trim.end = duration.value
    time.value = Math.min(5, duration.value / 2)
    const s = job.value.settings || job.value.cancelled_settings
    if (!s) {
      void search.start(time.value)
      return
    }
    corners.value = s.corners
    cornersT.value = s.corners_t ?? null
    if (cornersT.value !== null) time.value = cornersT.value
    form.four = toFour(s.players?.length ? s.players : null, s.names)
    form.near = s.near_at_start || ''
    form.format = s.format || 1
    form.sets = [...(s.score_start?.sets || [0, 0])]
    form.games = [...(s.score_start?.games || [0, 0])]
    form.points = [...(s.score_start?.points || [0, 0])]
    form.server = s.score_start?.server || ''
    form.level = s.level || 'club'
    form.lefties = { A: s.hands?.A === 'left', B: s.hands?.B === 'left' }
    hud.value = withDefaults(s.hud, hud.value.lang, PADEL_HUD.defaults)
    if (s.trim) Object.assign(trim, { on: true, start: s.trim[0], end: s.trim[1] })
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

// ---------------------------------------------------------------- the HUD
const scene = ref<Scene>('rally')
/** the picture it is shown on: the one the marks were placed on, until another is chosen */
const lookAt = ref<number | null>(null)
const hudT = computed(() => lookAt.value ?? cornersT.value ?? time.value)
/** what its preview depends on besides itself */
const about = computed(() => ({ corners: corners.value, t: hudT.value, players: fromFour(form.four).players }))
const draw = (look: HudOptions, moment: Scene, signal: AbortSignal) =>
  padelApi.hudSample(id.value, { ...about.value, hud: look, scene: moment }, signal)

// the step is in the address: the browser's back button returns to the court, not to the home page
const STEPS = ['match', 'hud'] as const
type Step = (typeof STEPS)[number]
const step = computed<Step>(() => (route.query.step === 'hud' && placed.value ? 'hud' : 'match'))
const go = (to: Step) => router.push({ query: to === 'hud' ? { step: 'hud' } : {} })
const stepName = (s: Step) => t(s === 'match' ? 'tennis.padel.step' : 'tt.setup.steps.hud')

async function start() {
  if (!job.value) return
  busy.value = true
  error.value = ''
  const two = (v: number[]) => v.map((n) => Math.max(0, Math.trunc(Number(n)) || 0)) as [number, number]
  try {
    await api.start(id.value, {
      ...fromFour(form.four),
      corners: corners.value,
      corners_t: cornersT.value,
      mode: 'doubles',
      near_at_start: form.near,
      format: form.format,
      score_start: {
        sets: two(form.sets),
        games: two(form.games),
        points: two(form.points),
        server: form.server || null,
      },
      level: form.level,
      hands: { ...(form.lefties.A && { A: 'left' }), ...(form.lefties.B && { B: 'left' }) },
      trim: trim.on ? [trim.start, trim.end] : null,
      init_time: 0,
      focal: null,
      point_overrides: {},
      hud: hud.value,
    })
    router.push({ name: 'padel-job', params: { id: id.value } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="container tt tn wide">
    <RouterLink :to="{ name: 'padel-home' }" class="muted small">← {{ t('tennis.back') }}</RouterLink>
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
          {{ stepName(s) }}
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
          <HudDesigner
            v-model="hud"
            v-model:scene="scene"
            :names="[nameOf(0), nameOf(1)]"
            :store="padelHudStore"
            :kit="PADEL_HUD"
          />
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
          <h2>{{ t('tennis.padel.court') }}</h2>
          <div class="row">
            <button class="btn sm" :disabled="looking === 'searching'" @click="searchAgain">
              {{ t('tennis.padel.search') }}
            </button>
            <button class="btn sm ghost" :disabled="!corners.length" @click="clear">{{ t('tt.setup.clear') }}</button>
          </div>
        </header>
        <!-- laid out the same while the court is looked for: no button comes under the pointer when it is found -->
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
              {{ t('tennis.padel.confirm') }}
            </button>
            <button class="btn" :disabled="looking !== 'found' || !more" @click="searchElsewhere">
              {{ t('tt.setup.elsewhere') }}
            </button>
            <button class="btn" @click="clear">{{ t('tennis.padel.byHand') }}</button>
          </div>
        </div>
        <CourtCorners v-model="corners" :width="job.meta.width" :height="job.meta.height" @moved="moved">
          <img :src="frameUrl" alt="" draggable="false" />
        </CourtCorners>
        <div class="row moment">
          <input v-model.number="time" type="range" min="0" :max="duration" step="0.1" />
          <span class="mono">{{ clock(time) }}</span>
        </div>
        <small>{{ t('tennis.padel.cornersHelp') }}</small>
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
        <fieldset>
          <legend>{{ t('tennis.padel.pairs') }}</legend>
          <PlayersAtStart
            :id="id"
            v-model:near="form.near"
            v-model:shown="shown"
            padel
            :at="startAt"
            :width="job.meta.width"
            :height="job.meta.height"
            :waiting="t('tennis.padel.waiting')"
          >
            <!-- the two of an end stand in this order on its picture -->
            <template #name="{ side }">
              <div class="stack" role="group" :aria-label="t('tennis.padel.pair', { side })">
                <strong>{{ t('tennis.padel.pair', { side }) }}</strong>
                <label v-for="[where, k] in PLACES" :key="where" class="field">
                  {{ t(`tennis.padel.${where}`) }}
                  <input v-model="form.four[side === 'A' ? 0 : 1][k]" maxlength="40" />
                </label>
              </div>
            </template>
          </PlayersAtStart>
          <FourNames v-if="!shown" v-model="form.four" />
          <div class="two">
            <label v-for="side in SIDES" :key="side" class="field">
              {{ t('tennis.padel.hand', { side }) }}
              <select v-model="form.lefties[side]">
                <option :value="false">{{ t('tennis.padel.righties') }}</option>
                <option :value="true">{{ t('tennis.padel.lefties') }}</option>
              </select>
            </label>
          </div>
          <label v-if="!shown" class="field">
            {{ t('tennis.setup.near') }}
            <select v-model="form.near">
              <option value="">{{ t('tennis.setup.nearAuto') }}</option>
              <option v-for="(side, k) in SIDES" :key="side" :value="side">{{ nameOf(k) }}</option>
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
              <tr v-for="k in [0, 1]" :key="k">
                <th>{{ nameOf(k) }}</th>
                <td><input v-model.number="form.sets[k]" type="number" min="0" max="3" /></td>
                <td><input v-model.number="form.games[k]" type="number" min="0" max="7" /></td>
                <td>
                  <select v-model.number="form.points[k]">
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
              <option v-for="(side, k) in SIDES" :key="side" :value="side">{{ nameOf(k) }}</option>
            </select>
          </label>
        </fieldset>
        <div class="row ahead">
          <button class="btn" :disabled="!ready" @click="start">
            {{ busy ? t('tt.setup.starting') : t('tt.setup.start') }}
          </button>
          <button class="btn primary" :disabled="!ready" @click="go('hud')">{{ t('tt.setup.toHud') }} →</button>
        </div>
        <small v-if="!placed">{{
          t(corners.length === 4 ? 'tennis.padel.needConfirm' : 'tennis.padel.needMarks')
        }}</small>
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
.score input,
.score select {
  width: 64px;
}
.check {
  display: flex;
  gap: 8px;
  align-items: center;
}
</style>
