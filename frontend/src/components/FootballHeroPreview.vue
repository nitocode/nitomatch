<script setup lang="ts">
// A football screen for the landing hero, all simulated in the browser: the match seen from above with its live
// statistics ("match"), or the card of one player with his heat map ("player"). It moves only while `active`, and
// its counters start again each time it comes back on screen.
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'

const props = defineProps<{ view: 'match' | 'player'; active: boolean }>()
const { t, n } = useI18n()

const BLUE = '#4fd8ff'
const ORANGE = '#ffb547'
// a five-a-side pitch drawn 100 x 60, blue attacking to the right
const HOME: [number, number, number][] = [
  [7, 30, 1],
  [27, 16, 4],
  [27, 44, 5],
  [45, 22, 8],
  [47, 40, 10],
]
const AWAY: [number, number, number][] = HOME.map(([x, y, num], i) => [
  100 - x - 3,
  60 - y + (i ? 2 : 0),
  [1, 3, 6, 7, 9][i],
])
// who has the ball, one after the other (0-4 blue, 5-9 orange)
const CHAIN = [1, 3, 4, 3, 8, 7, 9, 2, 4, 3]
const PASS_S = 1.25

const time = ref(0)
let raf = 0
let last = 0
const tick = (now: number) => {
  if (last) time.value += Math.min(0.05, (now - last) / 1000)
  last = now
  raf = requestAnimationFrame(tick)
}
const progress = ref(0) // 0 -> 1 when the screen comes on: the numbers count up
let started = 0
const count = (now: number) => {
  if (!started) started = now
  progress.value = Math.min(1, (now - started) / 1400)
  if (progress.value < 1 && props.active) requestAnimationFrame(count)
}
watch(
  () => props.active,
  (on) => {
    cancelAnimationFrame(raf)
    last = 0
    if (!on) return
    raf = requestAnimationFrame(tick)
    started = 0
    progress.value = 0
    requestAnimationFrame(count)
  },
  { immediate: true },
)
onBeforeUnmount(() => cancelAnimationFrame(raf))

const ease = (x: number) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2)
const base = (i: number) => (i < 5 ? HOME[i] : AWAY[i - 5])

/** where each player is at time s: his place, the whole team sliding with the ball, a small wobble */
function placeAt(s: number, ballX: number) {
  return Array.from({ length: 10 }, (_, i) => {
    const [x, y, num] = base(i)
    const keeper = i === 0 || i === 5
    const slide = keeper ? (ballX - 50) * 0.06 : (ballX - 50) * 0.32
    return {
      x: x + slide + Math.sin(s * 0.9 + i * 1.7) * (keeper ? 0.6 : 2.2),
      y: y + Math.cos(s * 0.7 + i * 2.3) * (keeper ? 2 : 3),
      num,
      blue: i < 5,
    }
  })
}
const scene = computed(() => {
  const s = time.value
  const k = Math.floor(s / PASS_S)
  const f = ease((s / PASS_S) % 1)
  const from = CHAIN[k % CHAIN.length]
  const to = CHAIN[(k + 1) % CHAIN.length]
  // first guess of the ball to slide the teams, then the ball between the two players
  const rough = placeAt(s, 50)
  const bx0 = rough[from].x + (rough[to].x - rough[from].x) * f
  const players = placeAt(s, bx0)
  const a = players[from]
  const b = players[to]
  const ball = { x: a.x + (b.x - a.x) * f + 1.2, y: a.y + (b.y - a.y) * f - 0.6 }
  return { players, ball, holder: f < 0.5 ? from : to }
})

const clockText = computed(() => {
  const s = 34 * 60 + 12 + Math.floor(time.value)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
})
const up = (v: number) => v * ease(progress.value)
const STATS = computed(() => [
  { key: 'possession', a: 54, b: 46, unit: '%' },
  { key: 'shots', a: 7, b: 4, unit: '' },
  { key: 'passes', a: 82, b: 76, unit: '%' },
  { key: 'distance', a: 18.4, b: 17.9, unit: ' km', digits: 1 },
])

// the player card: number 10, where he went (heat map), what he did
const HEAT: [number, number, number, number][] = [
  [62, 36, 16, 0.9],
  [74, 26, 12, 0.75],
  [52, 44, 13, 0.6],
  [82, 34, 9, 0.7],
  [44, 30, 11, 0.45],
  [68, 48, 8, 0.5],
]
const CARD = [
  { key: 'distance', v: 4.2, unit: ' km', digits: 1 },
  { key: 'topSpeed', v: 27.4, unit: ' km/h', digits: 1 },
  { key: 'sprints', v: 18, unit: '' },
  { key: 'passes', v: 31, unit: '', extra: '87 %' },
  { key: 'shots', v: 4, unit: '' },
  { key: 'goals', v: 2, unit: '' },
]
// his speed over the last minutes: drawn from left to right as the card comes on
const SPEED = [8, 11, 9, 14, 22, 27, 18, 12, 10, 16, 24, 20, 13, 9, 12, 19, 26, 21, 14, 11]
const speedPath = computed(() =>
  SPEED.map((v, i) => `${i ? 'L' : 'M'}${(i / (SPEED.length - 1)) * 100},${30 - v}`).join(' '),
)
const fmt = (v: number, digits = 0) => n(v, { minimumFractionDigits: digits, maximumFractionDigits: digits })
</script>

<template>
  <div class="fhp" :class="view">
    <div class="in">
      <!-- ======================================== the match from above -->
      <template v-if="view === 'match'">
        <div class="board">
          <span class="team"><i :style="{ background: BLUE }" />Les Bleus</span>
          <b class="score">2 – 1</b>
          <span class="team right">FC Orange<i :style="{ background: ORANGE }" /></span>
          <span class="clock">{{ clockText }}</span>
        </div>
        <div class="body">
          <svg class="pitch" viewBox="-3 -3 106 66" aria-hidden="true">
            <rect x="0" y="0" width="100" height="60" rx="1.5" class="grass" />
            <g class="lines">
              <rect x="0" y="0" width="100" height="60" rx="1.5" />
              <line x1="50" y1="0" x2="50" y2="60" />
              <circle cx="50" cy="30" r="8" />
              <path d="M0,18 h10 v24 h-10 M100,18 h-10 v24 h10" />
              <rect x="-2.5" y="25" width="2.5" height="10" />
              <rect x="100" y="25" width="2.5" height="10" />
            </g>
            <g v-for="(p, i) in scene.players" :key="i" :transform="`translate(${p.x} ${p.y})`">
              <circle v-if="i === scene.holder" r="4.4" class="halo" :style="{ stroke: p.blue ? BLUE : ORANGE }" />
              <circle r="2.8" :fill="p.blue ? BLUE : ORANGE" class="dot" />
              <text y="1.15" class="num">{{ p.num }}</text>
            </g>
            <circle :cx="scene.ball.x" :cy="scene.ball.y" r="1.2" class="ball" />
          </svg>
          <div class="stats">
            <div v-for="s in STATS" :key="s.key" class="stat">
              <div class="row">
                <b :style="{ color: BLUE }">{{ fmt(up(s.a), s.digits) }}{{ s.unit }}</b>
                <span>{{ t(`landing.foot.${s.key}`) }}</span>
                <b :style="{ color: ORANGE }">{{ fmt(up(s.b), s.digits) }}{{ s.unit }}</b>
              </div>
              <div class="bar">
                <i :style="{ width: `${(up(s.a) / (s.a + s.b)) * 100}%`, background: BLUE }" />
                <i :style="{ width: `${(up(s.b) / (s.a + s.b)) * 100}%`, background: ORANGE }" />
              </div>
            </div>
          </div>
        </div>
      </template>

      <!-- ======================================== one player's card -->
      <template v-else>
        <div class="card-head">
          <span class="shirt" :style="{ background: BLUE }">10</span>
          <div>
            <b class="name">Yanis</b>
            <span class="sub">Les Bleus · {{ t('landing.foot.role') }}</span>
          </div>
          <span class="clock">{{ t('landing.foot.recognised') }}</span>
        </div>
        <div class="body">
          <div class="left">
            <svg class="pitch" viewBox="-3 -3 106 66" aria-hidden="true">
              <defs>
                <radialGradient id="fhp-heat">
                  <stop offset="0" stop-color="#ff4d5a" stop-opacity="0.95" />
                  <stop offset="0.45" stop-color="#ffb547" stop-opacity="0.55" />
                  <stop offset="1" stop-color="#ffb547" stop-opacity="0" />
                </radialGradient>
              </defs>
              <rect x="0" y="0" width="100" height="60" rx="1.5" class="grass" />
              <g class="heat" :style="{ opacity: progress }">
                <circle
                  v-for="(h, i) in HEAT"
                  :key="i"
                  :cx="h[0]"
                  :cy="h[1]"
                  :r="h[2] * (0.6 + 0.4 * progress)"
                  fill="url(#fhp-heat)"
                  :opacity="h[3]"
                />
              </g>
              <g class="lines">
                <rect x="0" y="0" width="100" height="60" rx="1.5" />
                <line x1="50" y1="0" x2="50" y2="60" />
                <circle cx="50" cy="30" r="8" />
                <path d="M0,18 h10 v24 h-10 M100,18 h-10 v24 h10" />
              </g>
            </svg>
            <div class="speed">
              <span class="label">{{ t('landing.foot.speed') }}</span>
              <svg viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
                <defs>
                  <clipPath id="fhp-speed"><rect x="0" y="0" :width="100 * progress" height="32" /></clipPath>
                </defs>
                <path :d="speedPath" class="line" clip-path="url(#fhp-speed)" />
              </svg>
            </div>
          </div>
          <ul class="card">
            <li v-for="c in CARD" :key="c.key">
              <b>{{ fmt(up(c.v), c.digits) }}{{ c.unit }}</b>
              <span
                >{{ t(`landing.foot.${c.key}`) }}<template v-if="c.extra"> · {{ c.extra }}</template></span
              >
            </li>
          </ul>
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.fhp {
  container-type: inline-size;
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 7px;
  overflow: hidden;
  background:
    radial-gradient(120% 90% at 30% 0%, rgba(79, 216, 255, 0.12), transparent 60%),
    linear-gradient(180deg, #0b1620, #05090d);
  color: #fff;
}
/* sizes in cqw follow the width of the screen (the container is .fhp, so they go on the element inside) */
.in {
  height: 100%;
  box-sizing: border-box;
  display: grid;
  grid-template-rows: auto 1fr;
  /* the bottom stays clear for the badge the hero lays on its frame */
  padding: 3.2cqw 3.6cqw 7.5cqw;
  gap: 2cqw;
  font-size: 2.3cqw;
  line-height: 1.2;
  white-space: nowrap;
}
.board,
.card-head {
  display: flex;
  align-items: center;
  gap: 1.6cqw;
  font-weight: 700;
}
.board .team {
  display: inline-flex;
  align-items: center;
  gap: 1cqw;
}
.board .team i {
  width: 1.4cqw;
  height: 1.4cqw;
  border-radius: 50%;
}
.score {
  font-size: 3.6cqw;
  padding: 0.2cqw 1.6cqw;
  border-radius: 0.8cqw;
  background: rgba(255, 255, 255, 0.08);
  font-variant-numeric: tabular-nums;
}
.clock {
  margin-left: auto;
  font-size: 1.9cqw;
  font-weight: 600;
  letter-spacing: 0.06em;
  color: rgba(255, 255, 255, 0.7);
  font-variant-numeric: tabular-nums;
}
.body {
  display: grid;
  grid-template-columns: 1.45fr 1fr;
  gap: 3cqw;
  min-height: 0;
  align-items: center;
}
.pitch {
  width: 100%;
  display: block;
}
.grass {
  fill: #1d6a3f;
}
.lines {
  fill: none;
  stroke: rgba(255, 255, 255, 0.75);
  stroke-width: 0.45;
}
.dot {
  stroke: rgba(0, 0, 0, 0.45);
  stroke-width: 0.4;
}
.num {
  font-size: 2.9px;
  font-weight: 800;
  text-anchor: middle;
  fill: #05090d;
}
.halo {
  fill: none;
  stroke-width: 0.5;
  opacity: 0.8;
}
.ball {
  fill: #fff;
  stroke: #05090d;
  stroke-width: 0.35;
}
.stats {
  display: grid;
  gap: 1.8cqw;
}
.stat .row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 1cqw;
  font-variant-numeric: tabular-nums;
}
.stat .row span {
  font-size: 1.8cqw;
  color: rgba(255, 255, 255, 0.65);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.bar {
  display: flex;
  gap: 0.4cqw;
  height: 0.9cqw;
  margin-top: 0.7cqw;
}
.bar i {
  border-radius: 0.5cqw;
}
/* player card */
.shirt {
  display: grid;
  place-items: center;
  width: 5.4cqw;
  height: 5.4cqw;
  border-radius: 1cqw;
  color: #05090d;
  font-size: 2.8cqw;
  font-weight: 900;
}
.card-head .name {
  display: block;
  font-size: 3cqw;
}
.card-head .sub {
  font-size: 1.8cqw;
  font-weight: 500;
  color: rgba(255, 255, 255, 0.65);
}
.player .body {
  grid-template-columns: 1.2fr 1fr;
}
.left {
  display: grid;
  gap: 1cqw;
}
.speed .label {
  font-size: 1.6cqw;
  color: rgba(255, 255, 255, 0.6);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.speed svg {
  width: 100%;
  height: 3.6cqw;
  display: block;
}
.speed .line {
  fill: none;
  stroke: #5cf2a6;
  stroke-width: 1.4;
  vector-effect: non-scaling-stroke;
}
.card {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.4cqw;
}
.card li {
  display: grid;
  gap: 0.3cqw;
  padding: 1.3cqw 1.5cqw;
  border-radius: 1cqw;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.08);
}
.card b {
  font-size: 3cqw;
  font-variant-numeric: tabular-nums;
}
.card span {
  font-size: 1.6cqw;
  color: rgba(255, 255, 255, 0.65);
}
</style>
