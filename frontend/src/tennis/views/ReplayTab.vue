<script setup lang="ts">
// A point replayed on a plan: the players where the analysis placed them, the ball along its fitted flights (seen
// from above with its shadow, and from the side with its height over the net), the bounces.
import { computed, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import CourtPlan from '../components/CourtPlan.vue'
import { racketApi, clock, type Match, type Tracks } from '../lib/api'
import { court } from '../lib/court'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const api = racketApi(padel)
const { LENGTH, NET_Y } = court(padel)

const props = defineProps<{ id: string; match: Match }>()
const { t } = useI18n()
const which = ref(0)
const tracks = ref<Tracks | null>(null)
const now = ref(0)
const playing = ref(false)
const rate = ref(1)
const point = computed(() => props.match.points[which.value])
const span = computed(() => (point.value ? [point.value.t0 - 0.5, point.value.t1 + 0.8] : [0, 0]))
const flights = computed(() =>
  (point.value?.rallies.flatMap((r) => r.hits) || []).filter((h) => h.flight?.ok && h.flight.path),
)

async function load() {
  stop()
  tracks.value = null
  if (!point.value) return
  now.value = span.value[0]
  tracks.value = await api.tracks(props.id, span.value[0], span.value[1]).catch(() => null)
}
let raf = 0
let last = 0
function frame(ts: number) {
  if (last) now.value += ((ts - last) / 1000) * rate.value
  last = ts
  if (now.value >= span.value[1]) {
    now.value = span.value[1]
    playing.value = false
    return
  }
  raf = requestAnimationFrame(frame)
}
function play() {
  if (now.value >= span.value[1] - 0.05) now.value = span.value[0]
  playing.value = true
  last = 0
  raf = requestAnimationFrame(frame)
}
function stop() {
  playing.value = false
  cancelAnimationFrame(raf)
}
onUnmounted(stop)
watch(which, load, { immediate: true })

const players = computed(() => {
  const tr = tracks.value
  if (!tr) return []
  const i = Math.round((now.value - tr.t0) * tr.sps)
  return tr.pos.map((row, slot) => {
    const p = row[Math.min(Math.max(i, 0), row.length - 1)]
    return p && p[0] != null && p[1] != null ? { slot, x: p[0] as number, y: p[1] as number, end: tr.side[slot] } : null
  })
})

/** the ball now: on the flight of the last hit before now, if its fitted path reaches now */
const ball = computed(() => {
  let cur = null
  for (const h of flights.value) if (h.t <= now.value) cur = h
  if (!cur || !cur.flight?.path || !cur.flight.path_dt) return null
  const k = (now.value - cur.t) / cur.flight.path_dt
  const path = cur.flight.path
  if (k > path.length - 1) return null
  const i = Math.floor(k)
  const f = k - i
  const a = path[i]
  const b = path[Math.min(i + 1, path.length - 1)]
  return { x: a[0] + (b[0] - a[0]) * f, y: a[1] + (b[1] - a[1]) * f, z: a[2] + (b[2] - a[2]) * f }
})
const bounces = computed(() =>
  flights.value
    .filter((h) => h.flight!.bounce && h.flight!.bounce_t != null && h.flight!.bounce_t <= now.value)
    .map((h) => ({ x: h.flight!.bounce![0], y: h.flight!.bounce![1] })),
)
// side view: along the court (y) against the height (z)
const SIDE_H = 5
const profile = computed(() =>
  flights.value
    .filter((h) => h.t <= now.value)
    .map((h) => {
      const p = h.flight!.path!
      const n = Math.min(p.length, Math.floor((now.value - h.t) / h.flight!.path_dt!) + 1)
      return p
        .slice(0, n)
        .map((q) => `${q[1].toFixed(2)},${(SIDE_H - Math.min(q[2], SIDE_H)).toFixed(2)}`)
        .join(' ')
    }),
)
const label = (i: number) => {
  const p = props.match.points[i]
  return `${clock(p.t0)} · ${p.score_before.text}`
}
</script>

<template>
  <div class="grid">
    <section class="panel">
      <div class="row">
        <select v-model.number="which">
          <option v-for="(p, i) in match.points" :key="p.id" :value="i">{{ label(i) }}</option>
        </select>
        <button class="btn sm" @click="which = Math.max(0, which - 1)">‹</button>
        <button class="btn sm" @click="which = Math.min(match.points.length - 1, which + 1)">›</button>
        <button class="btn sm primary" @click="playing ? stop() : play()">
          {{ playing ? t('tennis.replay.pause') : t('tennis.replay.play') }}
        </button>
        <select v-model.number="rate">
          <option :value="1">1×</option>
          <option :value="0.5">0,5×</option>
          <option :value="0.25">0,25×</option>
        </select>
      </div>
      <input v-model.number="now" type="range" :min="span[0]" :max="span[1]" step="0.02" @input="stop" />
      <CourtPlan :back="5">
        <template #default="{ x, y }">
          <circle v-for="(b, i) in bounces" :key="`b${i}`" :cx="x(b.x)" :cy="y(b.y)" r="0.22" class="bounce" />
          <template v-for="p in players" :key="p ? p.slot : Math.random()">
            <g v-if="p">
              <circle :cx="x(p.x)" :cy="y(p.y)" r="0.45" :class="p.end === 0 ? 'near' : 'far'" />
            </g>
          </template>
          <template v-if="ball">
            <circle :cx="x(ball.x)" :cy="y(ball.y)" r="0.16" class="shadow" />
            <circle :cx="x(ball.x)" :cy="y(ball.y)" :r="0.14 + ball.z * 0.05" class="ball" />
          </template>
        </template>
      </CourtPlan>
    </section>
    <section class="panel">
      <h2>{{ t('tennis.replay.side') }}</h2>
      <svg :viewBox="`-3 0 ${LENGTH + 6} ${SIDE_H}`" class="side" preserveAspectRatio="xMidYMid meet">
        <rect x="-3" :y="SIDE_H - 0.02" :width="LENGTH + 6" height="0.05" class="ground" />
        <line :x1="NET_Y" :x2="NET_Y" :y1="SIDE_H" :y2="SIDE_H - (padel ? 0.88 : 0.914)" class="netline" />
        <polyline v-for="(pts, i) in profile" :key="i" :points="pts" class="arc" />
        <circle v-if="ball" :cx="ball.y" :cy="SIDE_H - Math.min(ball.z, SIDE_H)" r="0.12" class="ball" />
      </svg>
      <small>{{ t('tennis.replay.help') }}</small>
      <p v-if="!flights.length" class="muted">{{ t('tennis.replay.noFlight') }}</p>
    </section>
  </div>
</template>

<style scoped>
.grid {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  align-items: start;
}
@media (max-width: 900px) {
  .grid {
    grid-template-columns: 1fr;
  }
}
input[type='range'] {
  width: 100%;
}
.near {
  fill: #4fd8ff;
  stroke: #fff;
  stroke-width: 0.06;
}
.far {
  fill: #b48cff;
  stroke: #fff;
  stroke-width: 0.06;
}
.ball {
  fill: #dcff5a;
}
.shadow {
  fill: rgba(0, 0, 0, 0.45);
}
.bounce {
  fill: none;
  stroke: #dcff5a;
  stroke-width: 0.06;
}
.side {
  width: 100%;
  background: #12202c;
  border-radius: var(--radius);
}
.ground {
  fill: #2a5d8f;
}
.netline {
  stroke: #e8eef4;
  stroke-width: 0.08;
}
.arc {
  fill: none;
  stroke: #dcff5a;
  stroke-width: 0.05;
  stroke-opacity: 0.7;
}
</style>
