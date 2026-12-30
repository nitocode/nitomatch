<script setup lang="ts">
// The lead in one game, point after point: above the line player A leads, below player B. Each point carries the mark
// of who won it; hovering reads it, clicking watches it.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { MatchPoint } from '../lib/api'
import { howKey } from '../lib/play'

const props = defineProps<{ points: { p: MatchPoint; i: number }[]; names: [string, string] }>()
const emit = defineEmits<{ go: [point: number] }>()
const { t } = useI18n()
const W = 640
const H = 170
const L = 30
const R = 14
const leads = computed(() => {
  const first = props.points[0]?.p.score_before.points ?? [0, 0]
  // the score after the last point of a game is already the next game's 0-0
  const after = (p: MatchPoint) => {
    const [a, b] = p.score_before.points
    return p.winner === 0 ? a + 1 - b : a - (b + 1)
  }
  return [first[0] - first[1], ...props.points.map(({ p }) => after(p))]
})
const most = computed(() => Math.max(3, ...leads.value.map(Math.abs)))
const x = (k: number) => L + (k * (W - L - R)) / Math.max(1, leads.value.length - 1)
const y = (v: number) => H / 2 - (v * (H / 2 - 14)) / most.value
const line = computed(() => leads.value.map((v, k) => `${k ? 'L' : 'M'}${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join(''))
/** the wash on one side of the middle line */
const wash = (sign: number) => {
  const ys = leads.value.map((v) => (v * sign > 0 ? v : 0))
  return `M${x(0)} ${y(0)}${ys.map((v, k) => `L${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join('')}L${x(ys.length - 1)} ${y(0)}Z`
}
const ticks = computed(() => {
  const s = most.value > 6 ? 4 : 2
  const out: number[] = []
  for (let v = s; v <= most.value; v += s) out.push(v, -v)
  return out
})
const over = ref<number | null>(null)
const tip = computed(() => {
  if (over.value === null) return null
  const p = props.points[over.value]?.p
  if (!p) return null
  const [a, b] = p.score_before.points
  const lead = leads.value[over.value + 1]
  return {
    left: `${(100 * x(over.value + 1)) / W}%`,
    right: over.value + 1 > leads.value.length / 2,
    score: p.winner === 0 ? `${a + 1} – ${b}` : `${a} – ${b + 1}`,
    side: p.winner,
    how: t(`tt.how.${howKey(p)}`, { name: props.names[1 - p.winner] }),
    strokes: t('tt.points.strokes', { n: p.strokes }, p.strokes),
    lead:
      lead === 0
        ? t('tt.stats.even')
        : `${t('tt.stats.lead', { name: props.names[lead > 0 ? 0 : 1] })} (+${Math.abs(lead)})`,
  }
})
</script>

<template>
  <div class="lead" @pointerleave="over = null">
    <svg :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" role="img" :aria-label="names.join(' – ')">
      <g v-for="v in ticks" :key="v">
        <line :x1="L" :x2="W - R" :y1="y(v)" :y2="y(v)" class="grid" />
        <text :x="L - 6" :y="y(v) + 4" text-anchor="end">+{{ Math.abs(v) }}</text>
      </g>
      <path :d="wash(1)" class="wash a" />
      <path :d="wash(-1)" class="wash b" />
      <line :x1="L" :x2="W - R" :y1="y(0)" :y2="y(0)" class="zero" />
      <line v-if="over !== null" :x1="x(over + 1)" :x2="x(over + 1)" y1="6" :y2="H - 6" class="cross" />
      <path :d="line" class="line" />
      <g v-for="({ p, i }, k) in points" :key="p.id">
        <circle :cx="x(k + 1)" :cy="y(leads[k + 1])" r="5" :class="`w${p.winner}`" class="dot" />
        <rect
          :x="x(k + 1) - (W - L - R) / Math.max(1, points.length) / 2"
          y="0"
          :width="(W - L - R) / Math.max(1, points.length)"
          :height="H"
          class="hit"
          @pointerenter="over = k"
          @click="emit('go', i)"
        />
      </g>
    </svg>
    <div
      v-if="tip"
      class="tip"
      :style="tip.right ? { right: `calc(100% - ${tip.left} + 10px)` } : { left: `calc(${tip.left} + 10px)` }"
    >
      <b>{{ tip.score }}</b>
      <span class="named"
        ><i class="key" :class="`s${tip.side}`"></i>{{ t('tt.live.wins', { name: names[tip.side] }) }}</span
      >
      <small>{{ tip.how }} · {{ tip.strokes }}</small>
      <small>{{ tip.lead }}</small>
    </div>
  </div>
</template>

<style scoped>
.lead {
  position: relative;
}
svg {
  width: 100%;
  height: auto;
  display: block;
}
.grid {
  stroke: var(--line);
  stroke-width: 1;
}
.zero {
  stroke: var(--muted);
  stroke-width: 1;
}
.cross {
  stroke: var(--text);
  stroke-width: 1;
  opacity: 0.5;
}
text {
  fill: var(--muted);
  font-size: 12px;
}
.wash {
  opacity: 0.16;
}
.wash.a {
  fill: var(--fill-0);
}
.wash.b {
  fill: var(--fill-1);
}
.line {
  fill: none;
  stroke: var(--text);
  stroke-width: 2;
  stroke-linejoin: round;
  stroke-linecap: round;
}
.dot {
  stroke: #0e1822;
  stroke-width: 2;
}
.w0 {
  fill: var(--fill-0);
}
.w1 {
  fill: var(--fill-1);
}
.hit {
  fill: transparent;
  cursor: pointer;
}
.tip {
  position: absolute;
  top: 6px;
  display: grid;
  gap: 2px;
  padding: 8px 10px;
  background: #0b1520;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  pointer-events: none;
  z-index: 2;
  white-space: nowrap;
}
</style>
