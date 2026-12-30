<script setup lang="ts">
// A point replayed in 3D (lib/world.ts): turned around freely or seen as on television, from the video's camera, from
// behind a player, from the side or from above; played at any speed, slowed down at each stroke, stopped on one. The
// players stand where the video saw them (`tracks`), else where they struck the ball.
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, toRaw, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { clock, COLORS, type Match, type Side, type Tracks } from '../lib/api'
import { howKey, liveOf, placeAt, replaySpan, slowAt } from '../lib/play'
import { LENGTH } from '../lib/table'
import type { View, World } from '../lib/world'

const props = defineProps<{
  match: Match
  /** the point to open on */
  point?: number
  /** the players' places over a stretch of the video, null when they are not kept */
  tracks: (t0: number, t1: number, every: number) => Promise<Tracks | null>
}>()
const { t } = useI18n()

const which = ref(Math.min(Math.max(0, props.point ?? 0), Math.max(0, props.match.points.length - 1)))
const point = computed(() => props.match.points[which.value])
const span = computed<[number, number]>(() => (point.value ? replaySpan(point.value) : [0, 0]))
const now = ref(0)
const playing = ref(false)
const rate = ref(1)
const slow = ref(true)
const chain = ref(false)
const trail = ref(true)
/** the view chosen; none once the scene was turned by hand */
const view = ref<View | ''>('tv')
const VIEWS: View[] = ['tv', 'video', 'end0', 'end1', 'side', 'top']
const failed = ref(false)
const canvas = ref<HTMLCanvasElement | null>(null)
const stage = ref<HTMLElement | null>(null)
const world = shallowRef<World | null>(null)

const sideAt = (end: number) =>
  point.value ? (end === point.value.server_end ? point.value.server : 1 - point.value.server) : end
const viewName = (v: View) =>
  v === 'end0' || v === 'end1'
    ? t('tt.replay.views.a', { name: props.match.names[sideAt(v === 'end0' ? 0 : 1)] })
    : t(`tt.replay.views.${v}`)

let turn = 0
async function load() {
  // read hundreds of times a picture: the point itself, not what Vue watches
  const p = toRaw(point.value)
  if (!p) return
  const n = ++turn
  const [from, to] = span.value
  now.value = from
  const tracks: Tracks | null = await props.tracks(from, to, 1).catch(() => null)
  if (n === turn) world.value?.load(p, (side, at) => placeAt(p, tracks, side, at), [from, to])
}
let raf = 0
let last = 0
function frame(ts: number) {
  if (playing.value && last) {
    const pace = slow.value && point.value ? slowAt(point.value, now.value) : 1
    now.value += (Math.min(100, ts - last) / 1000) * rate.value * pace
    if (now.value >= span.value[1]) {
      if (chain.value && which.value + 1 < props.match.points.length) which.value += 1
      else {
        now.value = span.value[1]
        playing.value = false
      }
    }
  }
  last = ts
  world.value?.draw(now.value)
  raf = requestAnimationFrame(frame)
}
function toggle() {
  if (!playing.value && now.value >= span.value[1] - 0.03) now.value = span.value[0]
  playing.value = !playing.value
}
function go(time: number) {
  playing.value = false
  now.value = time
}
function look(v: View) {
  view.value = v
  world.value?.look(v)
}
let ro: ResizeObserver | null = null
onMounted(async () => {
  try {
    // three.js comes with this tab only
    const { World } = await import('../lib/world')
    if (!canvas.value || !stage.value) return
    const colors = (props.match.settings.hud?.colors ?? COLORS) as [string, string]
    const hand = (side: Side) => props.match.hands?.[side]?.hand ?? 'right'
    world.value = new World(canvas.value, {
      colors,
      names: props.match.names,
      hands: [hand('A'), hand('B')],
      kmh: t('tt.live.kmh'),
      eye: props.match.camera?.position ?? null,
      still: window.matchMedia('(prefers-reduced-motion: reduce)').matches,
    })
    ro = new ResizeObserver(([e]) => world.value?.size(e.contentRect.width, e.contentRect.height))
    ro.observe(stage.value)
    await world.value.ready()
    await load()
    await world.value.warm()
    // left before it was ready
    if (!canvas.value) return
    playing.value = true
    raf = requestAnimationFrame(frame)
  } catch (e) {
    console.warn(e)
    failed.value = true
  }
})
onBeforeUnmount(() => {
  cancelAnimationFrame(raf)
  ro?.disconnect()
  world.value?.dispose()
})
watch(which, load)
watch(trail, (on) => world.value && (world.value.flights = on))
const fullscreen = () => (document.fullscreenElement ? document.exitFullscreen() : stage.value?.requestFullscreen?.())

const live = computed(() => (point.value ? liveOf(point.value, now.value) : null))
const labels = computed(() =>
  props.match.points.map(
    (p) =>
      `${clock(p.t0)} · ${p.score_before.games.join('-')} · ${p.score_before.points.join(' – ')} · ${t('tt.points.strokes', { n: p.strokes }, p.strokes)}`,
  ),
)
const part = (s: number) => `${(100 * (s - span.value[0])) / Math.max(0.01, span.value[1] - span.value[0])}%`
const spun = computed(() => point.value?.hits.some((h) => h.spin !== undefined))
const behind = (h: { end: number; pos: [number, number] | null }) =>
  h.pos ? Math.max(0, h.end === 0 ? -h.pos[1] : h.pos[1] - LENGTH) : null
</script>

<template>
  <div class="replay">
    <section class="panel">
      <div class="row">
        <select v-model.number="which" class="which" :aria-label="t('tt.replay.point')">
          <option v-for="(p, i) in match.points" :key="p.id" :value="i">{{ labels[i] }}</option>
        </select>
        <button type="button" class="btn sm" :aria-label="t('tt.points.prev')" :disabled="which === 0" @click="which--">
          ‹
        </button>
        <button
          type="button"
          class="btn sm"
          :aria-label="t('tt.points.next')"
          :disabled="which >= match.points.length - 1"
          @click="which++"
        >
          ›
        </button>
        <span class="views" role="group" :aria-label="t('tt.replay.view')">
          <button
            v-for="v in VIEWS"
            :key="v"
            type="button"
            class="btn sm"
            :class="{ active: view === v }"
            :aria-pressed="view === v"
            @click="look(v)"
          >
            {{ viewName(v) }}
          </button>
        </span>
      </div>
      <p v-if="failed" class="notice warn">{{ t('tt.replay.noWebgl') }}</p>
      <div v-show="!failed" ref="stage" class="stage3d">
        <canvas ref="canvas" @pointerdown="view = ''"></canvas>
        <div v-if="point" class="over">
          <div class="board">
            <div v-for="s in [0, 1]" :key="s">
              <i class="key" :class="`s${s}`"></i><span>{{ match.names[s] }}</span>
              <small>{{ (now >= point.t1 ? point.score_after : point.score_before).games[s] }}</small>
              <b>{{ (now >= point.t1 ? point.score_after : point.score_before).points[s] }}</b>
            </div>
          </div>
          <div class="tag" v-if="now >= point.t1">
            <i class="key" :class="`s${point.winner}`"></i>
            <b>{{ t('tt.live.wins', { name: match.names[point.winner] }) }}</b> ·
            {{ t(`tt.how.${howKey(point)}`, { name: match.names[1 - point.winner] }) }}
          </div>
          <div class="tag" v-else-if="live?.last">
            <i class="key" :class="`s${live.last.side}`"></i>
            <b>{{ live.last.n }}. {{ t(`tt.kinds.${live.last.kind}`) }}</b>
            <template v-if="live.last.stroke"> · {{ t(`tt.strokesShort.${live.last.stroke}`) }}</template>
            <template v-if="live.last.speed_kmh != null"> · {{ Math.round(live.last.speed_kmh) }} km/h</template>
            <template v-if="live.last.spin"> · {{ t(`tt.spins.${live.last.spin}`) }}</template>
          </div>
        </div>
      </div>
      <div v-if="point" class="bar">
        <button type="button" class="btn primary" @click="toggle">
          {{ playing ? t('tt.replay.pause') : t('tt.replay.play') }}
        </button>
        <div class="line">
          <input
            v-model.number="now"
            type="range"
            :min="span[0]"
            :max="span[1]"
            step="0.01"
            :aria-label="t('tt.live.time')"
            @input="playing = false"
          />
          <div class="ticks">
            <button
              v-for="h in point.hits"
              :key="h.n"
              type="button"
              :class="`s${h.side}`"
              :style="{ left: part(h.t) }"
              :title="`${h.n}. ${t(`tt.kinds.${h.kind}`)}`"
              :aria-label="`${h.n}. ${t(`tt.kinds.${h.kind}`)}`"
              @click="go(h.t)"
            ></button>
          </div>
        </div>
        <select v-model.number="rate" :aria-label="t('tt.replay.speed')">
          <option v-for="r in [0.1, 0.25, 0.5, 1]" :key="r" :value="r">{{ r }}×</option>
        </select>
        <button type="button" class="btn sm" :class="{ active: slow }" :aria-pressed="slow" @click="slow = !slow">
          {{ t('tt.replay.slow') }}
        </button>
        <button type="button" class="btn sm" :class="{ active: chain }" :aria-pressed="chain" @click="chain = !chain">
          {{ t('tt.replay.next') }}
        </button>
        <button type="button" class="btn sm" :class="{ active: trail }" :aria-pressed="trail" @click="trail = !trail">
          {{ t('tt.replay.trail') }}
        </button>
        <button type="button" class="btn sm" @click="fullscreen">{{ t('tt.replay.full') }}</button>
      </div>
      <small>{{ t('tt.replay.help') }} {{ t('tt.replay.gestures') }} {{ t('tt.live.estimate') }}</small>
    </section>

    <section v-if="point" class="panel table-wrap">
      <h2>{{ t('tt.replay.strokes') }}</h2>
      <table>
        <tbody>
          <tr v-for="h in point.hits" :key="h.n" :class="{ on: live?.last?.n === h.n }" @click="go(h.t)">
            <td class="num">{{ h.n }}</td>
            <td>
              <span class="named"><i class="key" :class="`s${h.side}`"></i>{{ match.names[h.side] }}</span>
            </td>
            <td>
              {{ t(`tt.kinds.${h.kind}`)
              }}<template v-if="h.stroke"> · {{ t(`tt.strokesShort.${h.stroke}`) }}</template>
              <small v-if="!h.seen"> {{ t('tt.replay.guessed') }}</small>
            </td>
            <td class="num">{{ h.speed_kmh != null ? `${Math.round(h.speed_kmh)} km/h` : '–' }}</td>
            <td v-if="spun">{{ h.spin ? t(`tt.spins.${h.spin}`) : '–' }}</td>
            <td>
              {{
                h.landing
                  ? t('tt.zone', { depth: t(`tt.depth.${h.landing.depth}`), lane: t(`tt.lane.${h.landing.lane}`) })
                  : '–'
              }}
            </td>
            <td class="num" :title="t('tt.stats.behind')">
              {{ behind(h) != null ? `${behind(h)!.toFixed(1)} m` : '–' }}
            </td>
          </tr>
        </tbody>
      </table>
    </section>
  </div>
</template>

<style scoped>
.replay {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1fr) minmax(320px, 460px);
  align-items: start;
}
@media (max-width: 1180px) {
  .replay {
    grid-template-columns: minmax(0, 1fr);
  }
}
.which {
  max-width: 330px;
}
.views {
  display: inline-flex;
  gap: 4px;
  flex-wrap: wrap;
}
.stage3d {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  min-height: 260px;
  border-radius: var(--radius);
  overflow: hidden;
  background: #070d14;
}
canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  touch-action: none;
  cursor: grab;
}
.over {
  position: absolute;
  inset: 12px;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  pointer-events: none;
}
.board,
.tag {
  background: rgba(10, 18, 26, 0.82);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 8px 12px;
}
.board > div {
  display: flex;
  gap: 8px;
  align-items: center;
  font-variant-numeric: tabular-nums;
}
.board span {
  flex: 1;
  min-width: 70px;
}
.board b {
  min-width: 22px;
  text-align: right;
  font-size: 17px;
}
.tag {
  display: flex;
  gap: 6px;
  align-items: center;
}
.bar {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.bar select {
  width: auto;
}
.line {
  position: relative;
  flex: 1 1 260px;
  padding-bottom: 10px;
}
.line input {
  width: 100%;
  margin: 0;
}
.ticks {
  position: absolute;
  left: 8px;
  right: 8px;
  bottom: 0;
  height: 10px;
}
.ticks button {
  all: unset;
  position: absolute;
  width: 9px;
  height: 9px;
  margin-left: -4px;
  border-radius: 50%;
  cursor: pointer;
}
.ticks .s0 {
  background: var(--side-0);
}
.ticks .s1 {
  background: var(--side-1);
}
.ticks button:focus-visible {
  outline: 2px solid #fff;
}
tr {
  cursor: pointer;
}
td {
  padding-inline: 5px;
  font-size: 13px;
}
td small {
  display: block;
}
tr.on td {
  background: rgba(79, 216, 255, 0.1);
}
/* on a phone: a higher picture, and what is written over it kept small */
@media (max-width: 640px) {
  .stage3d {
    aspect-ratio: 5 / 4;
  }
  .over {
    inset: 8px;
    gap: 8px;
    font-size: 12px;
  }
  .board,
  .tag {
    padding: 5px 8px;
  }
  .board span {
    min-width: 0;
  }
  .board b {
    font-size: 14px;
  }
  .tag {
    flex-wrap: wrap;
    justify-content: flex-end;
  }
}
</style>
