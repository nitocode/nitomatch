<script setup lang="ts">
// The match: the video, the panels that follow it (LivePanel), a ribbon of every point, and the list of the points
// to filter, watch again and correct. A correction (the winner of a point, a rally that is not a point) is computed
// again on the server, the score that follows with it.
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import GameScores from '../components/GameScores.vue'
import LivePanel from '../components/LivePanel.vue'
import { clock, type Match, type MatchPoint, type Settings, type Side } from '../lib/api'
import { AFTER_S, BEFORE_S, doubtful, howKey, keyOf, pointAt } from '../lib/play'

const props = defineProps<{
  video: string
  /** the video's time when the part analysed starts */
  offset?: number
  match: Match
  editable: boolean
  /** a word on the video shown (not drawn yet, drawn before a correction) */
  note?: string
  /** a time to open the video at (a stroke picked in another tab) */
  at?: number | null
}>()
const emit = defineEmits<{
  correct: [changes: Partial<Pick<Settings, 'point_overrides' | 'game_scores'>>]
  replay: [point: number]
}>()
const { t } = useI18n()

const player = ref<HTMLVideoElement | null>(null)
/** read by what follows the video at every frame: held in an object, so that the page itself is not drawn again */
const time = reactive({ now: props.at ?? 0 })
const paused = ref(true)
const names = computed(() => props.match.names)
const points = computed(() => props.match.points)
const current = computed(() => pointAt(points.value, time.now))
/** the stroke just played, lit in the list for half a second */
const struck = computed(
  () => points.value[current.value]?.hits.find((h) => time.now >= h.t && time.now < h.t + 0.5)?.n ?? 0,
)

// ---- the video -------------------------------------------------------------------------------
let raf = 0
/** the panels follow the picture, not the four times a second a video says its time */
function tick() {
  const v = player.value
  if (v) {
    time.now = v.currentTime - (props.offset ?? 0)
    if (!v.paused && chain.value) skipDead(v)
  }
  raf = requestAnimationFrame(tick)
}
onMounted(() => (raf = requestAnimationFrame(tick)))
onBeforeUnmount(() => cancelAnimationFrame(raf))

const RATES = [0.25, 0.5, 1, 1.5]
const rate = ref(1)
watch(rate, (r) => player.value && (player.value.playbackRate = r))

/** the points back to back: after one, on to the next */
const chain = ref(false)
function skipDead(v: HTMLVideoElement) {
  const i = pointAt(points.value, time.now)
  const next = points.value[i + 1]
  const here = points.value[i]
  if (next && (!here || time.now > here.t1 + AFTER_S) && time.now < next.t0 - BEFORE_S - 0.2)
    v.currentTime = next.t0 - BEFORE_S + (props.offset ?? 0)
}
function seek(time: number, play = true) {
  const v = player.value
  if (!v) return
  v.currentTime = Math.max(0, time) + (props.offset ?? 0)
  if (play) v.play().catch(() => {})
}
const watchPoint = (p: MatchPoint) => seek(p.t0 - BEFORE_S)
function step(by: number) {
  const p = points.value[Math.min(points.value.length - 1, Math.max(0, current.value + by))]
  if (p) watchPoint(p)
}
function ready() {
  const v = player.value
  if (!v) return
  v.playbackRate = rate.value
  if (props.at != null) seek(props.at - 0.6)
  // a film often opens on black, or on people getting ready: shown at the first point instead
  else if (points.value.length) seek(points.value[0].t0 - BEFORE_S / 2, false)
}
function keys(ev: KeyboardEvent) {
  const el = ev.target as HTMLElement
  if (ev.ctrlKey || ev.metaKey || ev.altKey || ['INPUT', 'SELECT', 'TEXTAREA', 'VIDEO'].includes(el.tagName)) return
  if (ev.key === 'n') step(1)
  else if (ev.key === 'p') step(-1)
}
onMounted(() => window.addEventListener('keydown', keys))
onBeforeUnmount(() => window.removeEventListener('keydown', keys))

// ---- the list --------------------------------------------------------------------------------
const FILTERS = ['all', 'side0', 'side1', 'long', 'winner', 'check'] as const
type Filter = (typeof FILTERS)[number]
const filter = ref<Filter>('all')
const keep = (p: MatchPoint, f: Filter) =>
  f === 'all' ||
  (f === 'side0' && p.winner === 0) ||
  (f === 'side1' && p.winner === 1) ||
  (f === 'long' && p.strokes >= 7) ||
  (f === 'winner' && p.how === 'winner') ||
  (f === 'check' && (doubtful(p) || p.missed_before > 0 || p.let))
const count = (f: Filter) => points.value.filter((p) => keep(p, f)).length
const shown = computed(() => points.value.map((p, i) => ({ p, i })).filter(({ p }) => keep(p, filter.value)))
/** the games, for the headings of the list and the gaps of the ribbon */
const gameNo = (p: MatchPoint) => p.score_before.games[0] + p.score_before.games[1] + 1
const games = computed(() => {
  const out: { n: number; points: { p: MatchPoint; i: number }[] }[] = []
  points.value.forEach((p, i) => {
    const n = gameNo(p)
    if (out[out.length - 1]?.n !== n) out.push({ n, points: [] })
    out[out.length - 1].points.push({ p, i })
  })
  return out
})
const list = ref<HTMLElement | null>(null)
watch(current, async (i) => {
  await nextTick()
  const row = list.value?.querySelector<HTMLElement>(`[data-point="${i}"]`)
  if (!row || !list.value || paused.value) return
  // only the list moves, never the page
  const top = row.offsetTop - list.value.offsetTop
  if (top < list.value.scrollTop || top + row.offsetHeight > list.value.scrollTop + list.value.clientHeight)
    list.value.scrollTo({ top: top - 60, behavior: 'smooth' })
})

// ---- corrections -----------------------------------------------------------------------------
const overrides = computed(() => ({ ...(props.match.settings.point_overrides || {}) }))
function said(p: MatchPoint, w: { winner: Side } | { ignore: true } | null) {
  const o = overrides.value
  // the engine finds a correction by the time the point starts at, half a second around
  for (const k of Object.keys(o)) if (Math.abs(Number(k) - p.t0) <= 0.6) delete o[k]
  if (w) o[keyOf(p)] = w
  emit('correct', { point_overrides: o })
}
const ignored = computed(() => Object.values(overrides.value).filter((o) => o.ignore).length)
const restore = () =>
  emit('correct', { point_overrides: Object.fromEntries(Object.entries(overrides.value).filter(([, v]) => !v.ignore)) })
const scoreOf = (p: MatchPoint) => `${p.score_before.points[0]} – ${p.score_before.points[1]}`
</script>

<template>
  <div class="match">
    <div class="stage">
      <section class="panel film">
        <video
          ref="player"
          :src="video"
          controls
          preload="metadata"
          playsinline
          @loadedmetadata="ready"
          @play="paused = false"
          @pause="paused = true"
        ></video>
        <div class="row">
          <button
            type="button"
            class="btn sm"
            :title="`${t('tt.points.prev')} (P)`"
            :aria-label="t('tt.points.prev')"
            @click="step(-1)"
          >
            ‹
          </button>
          <button
            type="button"
            class="btn sm"
            :title="`${t('tt.points.next')} (N)`"
            :aria-label="t('tt.points.next')"
            @click="step(1)"
          >
            ›
          </button>
          <button
            type="button"
            class="btn sm"
            :class="{ active: chain }"
            :aria-pressed="chain"
            :title="t('tt.points.chainHelp')"
            @click="chain = !chain"
          >
            {{ t('tt.points.chain') }}
          </button>
          <span class="rates" role="group" :aria-label="t('tt.points.speed')">
            <button
              v-for="r in RATES"
              :key="r"
              type="button"
              class="btn sm"
              :class="{ active: rate === r }"
              :aria-pressed="rate === r"
              @click="rate = r"
            >
              {{ r }}×
            </button>
          </span>
          <button v-if="current >= 0" type="button" class="btn sm" @click="emit('replay', current)">
            {{ t('tt.points.replay') }}
          </button>
        </div>
        <div class="ribbon">
          <div v-for="g in games" :key="g.n" class="game" :style="{ flexGrow: g.points.length }">
            <small>{{ t('tt.live.game', { n: g.n }) }}</small>
            <div class="blocks">
              <button
                v-for="{ p, i } in g.points"
                :key="p.id"
                type="button"
                :class="[`w${p.winner}`, { on: i === current, dim: !keep(p, filter) }]"
                :style="{ height: `${8 + Math.min(18, p.strokes * 1.6)}px` }"
                :title="`${clock(p.t0)} · ${scoreOf(p)} · ${t('tt.live.wins', { name: names[p.winner] })} · ${t('tt.points.strokes', { n: p.strokes }, p.strokes)}`"
                :aria-label="`${scoreOf(p)}, ${t('tt.live.wins', { name: names[p.winner] })}`"
                @click="watchPoint(p)"
              ></button>
            </div>
          </div>
        </div>
        <small v-if="note">{{ note }}</small>
      </section>
      <section class="panel"><LivePanel :match="match" :time="time" /></section>
    </div>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('tt.points.title') }}</h2>
          <small>{{ t('tt.points.help') }}</small>
        </div>
        <button v-if="ignored && editable" type="button" class="btn sm ghost" @click="restore">
          {{ t('tt.points.restore', { n: ignored }, ignored) }}
        </button>
      </header>
      <GameScores v-if="editable" :match="match" @correct="emit('correct', { game_scores: $event })" />
      <div class="row" role="group" :aria-label="t('tt.points.filter')">
        <button
          v-for="f in FILTERS"
          :key="f"
          type="button"
          class="btn sm"
          :class="{ active: filter === f }"
          :aria-pressed="filter === f"
          @click="filter = f"
        >
          {{ t(`tt.points.filters.${f}`, { name: names[f === 'side1' ? 1 : 0] }) }} <small>{{ count(f) }}</small>
        </button>
      </div>
      <p v-if="!shown.length" class="muted">{{ t('tt.points.empty') }}</p>
      <ol ref="list" class="points">
        <li v-for="{ p, i } in shown" :key="p.id" :data-point="i" :class="[`w${p.winner}`, { on: i === current }]">
          <button type="button" class="go-to" @click="watchPoint(p)">
            <span class="time">{{ clock(p.t0) }}</span>
            <span class="score">
              <small>{{ p.score_before.games[0] }}-{{ p.score_before.games[1] }}</small> {{ scoreOf(p) }}
            </span>
            <span class="named won" :class="{ unsure: doubtful(p) }">
              <i class="key" :class="`s${p.winner}`"></i><b>{{ names[p.winner] }}</b>
              <em>{{ t(`tt.how.${howKey(p)}`, { name: names[1 - p.winner] }) }}</em>
            </span>
            <span class="served"
              ><small>{{ t('tt.points.server', { name: names[p.server] }) }}</small></span
            >
          </button>
          <div class="shots">
            <button
              v-for="h in p.hits"
              :key="h.n"
              type="button"
              class="shot"
              :class="[`s${h.side}`, { guessed: !h.seen, now: i === current && struck === h.n }]"
              :title="
                [t(`tt.kinds.${h.kind}`), h.stroke && t(`tt.strokes.${h.stroke}`), h.spin && t(`tt.spins.${h.spin}`)]
                  .filter(Boolean)
                  .join(' · ')
              "
              @click="seek(h.t - 0.5)"
            >
              {{ t(`tt.kinds.${h.kind}`) }}
              <b v-if="h.speed_kmh != null">{{ Math.round(h.speed_kmh) }}</b>
            </button>
            <small v-if="p.missed_before" class="warn">{{
              t('tt.points.missed', { n: p.missed_before }, p.missed_before)
            }}</small>
            <small v-if="p.let" class="warn">{{ t('tt.points.let') }}</small>
          </div>
          <div v-if="editable" class="fix">
            <small>{{ t('tt.points.wonBy') }}</small>
            <button
              v-for="(s, k) in ['A', 'B'] as Side[]"
              :key="s"
              type="button"
              class="btn sm"
              :class="{ active: p.winner === k }"
              :aria-pressed="p.winner === k"
              @click="said(p, { winner: s })"
            >
              {{ names[k] }}
            </button>
            <button v-if="p.corrected" type="button" class="btn sm ghost" @click="said(p, null)">
              {{ t('tt.points.auto') }}
            </button>
            <button type="button" class="btn sm ghost danger" @click="said(p, { ignore: true })">
              {{ t('tt.points.ignore') }}
            </button>
          </div>
        </li>
      </ol>
    </section>
  </div>
</template>

<style scoped>
.match {
  display: grid;
  gap: 16px;
  min-width: 0;
}
.stage {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1fr) minmax(300px, 380px);
  align-items: start;
}
@media (max-width: 1080px) {
  .stage {
    grid-template-columns: minmax(0, 1fr);
  }
}
video {
  width: 100%;
  max-height: 74vh;
  border-radius: var(--radius);
  background: #000;
}
.rates {
  display: inline-flex;
  gap: 4px;
}
.ribbon {
  display: flex;
  gap: 14px;
  min-width: 0;
}
.game {
  flex-basis: 0;
  min-width: 0;
  display: grid;
  gap: 4px;
}
.blocks {
  display: flex;
  gap: 2px;
  align-items: flex-end;
  height: 28px;
}
.blocks button {
  all: unset;
  box-sizing: border-box;
  flex: 1 1 0;
  min-width: 2px;
  border-radius: 3px 3px 0 0;
  cursor: pointer;
  opacity: 0.75;
}
.blocks .w0 {
  background: var(--fill-0);
}
.blocks .w1 {
  background: var(--fill-1);
}
.blocks .dim {
  opacity: 0.2;
}
.blocks button:hover,
.blocks .on {
  opacity: 1;
}
.blocks .on {
  outline: 2px solid #fff;
  outline-offset: 1px;
}
.blocks button:focus-visible {
  outline: 2px solid var(--accent-2);
}
.points {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
  max-height: 70vh;
  overflow: auto;
  position: relative;
}
.points li {
  border: 1px solid var(--line);
  border-left-width: 3px;
  border-radius: var(--radius);
  padding: 8px 10px;
  display: grid;
  gap: 6px 14px;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
}
.points li.w0 {
  border-left-color: var(--side-0);
}
.points li.w1 {
  border-left-color: var(--side-1);
}
.points li.on {
  background: rgba(79, 216, 255, 0.07);
}
.go-to {
  all: unset;
  cursor: pointer;
  display: flex;
  gap: 4px 14px;
  flex-wrap: wrap;
  align-items: baseline;
}
.go-to:focus-visible {
  outline: 2px solid var(--accent);
}
.time {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  min-width: 40px;
}
.score {
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  min-width: 84px;
}
.won em {
  color: var(--muted);
  font-style: normal;
  font-size: 13px;
}
.won.unsure em {
  color: var(--orange);
}
.shots {
  grid-column: 1;
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.shot {
  font: inherit;
  font-size: 12px;
  padding: 1px 8px;
  border-radius: 10px;
  background: var(--panel-2);
  color: var(--text);
  border: 1px solid var(--line);
  cursor: pointer;
  font-variant-numeric: tabular-nums;
}
.shot.s0 {
  border-color: rgba(79, 216, 255, 0.55);
}
.shot.s1 {
  border-color: rgba(255, 181, 71, 0.55);
}
.shot.guessed {
  border-style: dashed;
  color: var(--muted);
}
.shot.now {
  background: #fff;
  color: #04121c;
}
.warn {
  color: var(--orange) !important;
}
.fix {
  grid-column: 2;
  grid-row: 1 / span 2;
  display: flex;
  gap: 6px;
  align-items: center;
  flex-wrap: wrap;
}
@media (max-width: 1080px) {
  .points li {
    grid-template-columns: minmax(0, 1fr);
  }
  .fix {
    grid-column: 1;
    grid-row: auto;
  }
}
</style>
