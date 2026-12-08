<script setup lang="ts">
// Distance run in each stretch of the match (30 s), for up to three players compared: 2px lines, a legend, the
// name at the end of each line when the ends are apart, a crosshair with every value on hover.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { clock, num } from '../lib/format'
import { theme, type Theme } from '../lib/theme'
import { useWidth } from '../lib/width'

export interface Line {
  id: string
  label: string
  /** metres per bucket */
  values: number[]
}

const props = defineProps<{
  series: Line[]
  /** seconds per bucket */
  bucket: number
  look?: Theme
}>()
const { t } = useI18n()
const svg = ref<SVGSVGElement | null>(null)
const box = ref<HTMLElement | null>(null)
defineExpose({ svg })

const c = computed(() => props.look ?? theme.value)
const width = useWidth(box)
const H = 260
const L = 44
const T = 30
const B = 28
const W = computed(() => width.value)
const R = computed(() => (width.value < 480 ? 16 : 90)) // no room for end labels on a phone: the legend names
const n = computed(() => Math.max(1, ...props.series.map((s) => s.values.length)))
const max = computed(() => {
  const top = Math.max(1, ...props.series.flatMap((s) => s.values))
  const step = top > 100 ? 25 : 10
  return Math.ceil(top / step) * step
})
const x = (k: number) => L + (k + 0.5) * ((W.value - L - R.value) / n.value)
const y = (v: number) => T + (1 - v / max.value) * (H - T - B)
const ticks = computed(() => [0, 0.5, 1].map((f) => Math.round(max.value * f)))
const path = (values: number[]) =>
  values.map((v, k) => `${k ? 'L' : 'M'}${x(k).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
// end labels only when they stay apart; else the legend does the naming
const ends = computed(() => {
  const list = props.series.map((s, i) => ({ i, s, y: y(s.values.at(-1) ?? 0) })).sort((a, b) => a.y - b.y)
  const apart = R.value > 40 && list.every((e, k) => k === 0 || e.y - list[k - 1].y >= 14)
  return apart ? list : []
})
const hover = ref<{ k: number; cx: number; cy: number } | null>(null)
const move = (e: MouseEvent) => {
  if (!svg.value) return
  const bounds = svg.value.getBoundingClientRect()
  const px = ((e.clientX - bounds.left) / bounds.width) * W.value
  const k = Math.min(n.value - 1, Math.max(0, Math.floor(((px - L) / (W.value - L - R.value)) * n.value)))
  hover.value = { k, cx: e.clientX + 12, cy: e.clientY + 12 }
}
</script>

<template>
  <div ref="box" class="chart">
    <svg
      ref="svg"
      :viewBox="`0 0 ${W} ${H}`"
      role="img"
      :aria-label="t('football.chart.overTime')"
      font-family="Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
      @mousemove="move"
      @mouseleave="hover = null"
    >
      <g font-size="12" :fill="c.ink2">
        <template v-for="(s, i) in series" :key="s.id">
          <rect :x="L + i * (width < 480 ? 100 : 150)" y="10" width="14" height="4" rx="2" :fill="c.series[i]" />
          <text :x="L + i * (width < 480 ? 100 : 150) + 20" y="16">{{ s.label }}</text>
        </template>
      </g>
      <g v-for="tick in ticks" :key="tick">
        <line :x1="L" :x2="W - R" :y1="y(tick)" :y2="y(tick)" :stroke="tick ? c.grid : c.axis" stroke-width="1" />
        <text :x="L - 6" :y="y(tick) + 4" text-anchor="end" font-size="11" :fill="c.muted">{{ tick }} m</text>
      </g>
      <template v-for="k in n" :key="'x' + k">
        <text v-if="(k - 1) % 2 === 0" :x="x(k - 1)" :y="H - 8" text-anchor="middle" font-size="11" :fill="c.muted">
          {{ clock((k - 1) * bucket) }}
        </text>
      </template>
      <path
        v-for="(s, i) in series"
        :key="s.id"
        :d="path(s.values)"
        fill="none"
        :stroke="c.series[i]"
        stroke-width="2"
        stroke-linejoin="round"
        stroke-linecap="round"
      />
      <text
        v-for="e in ends"
        :key="'e' + e.i"
        :x="x(e.s.values.length - 1) + 8"
        :y="e.y + 4"
        font-size="12"
        :fill="c.ink2"
      >
        {{ e.s.label.slice(0, 10) }}
      </text>
      <g v-if="hover">
        <line :x1="x(hover.k)" :x2="x(hover.k)" :y1="T" :y2="H - B" :stroke="c.axis" stroke-width="1" />
        <circle
          v-for="(s, i) in series"
          :key="'d' + s.id"
          :cx="x(hover.k)"
          :cy="y(s.values[hover.k] ?? 0)"
          r="4"
          :fill="c.series[i]"
          :stroke="c.surface"
          stroke-width="2"
        />
      </g>
    </svg>
    <div v-if="hover" class="tooltip" :style="{ left: hover.cx + 'px', top: hover.cy + 'px' }">
      <div>{{ clock(hover.k * bucket) }}–{{ clock((hover.k + 1) * bucket) }}</div>
      <div v-for="(s, i) in series" :key="s.id">
        <span class="dot" :style="{ background: c.series[i] }"></span>
        {{ s.label }}: {{ num(s.values[hover.k] ?? 0, 0) }} m
      </div>
    </div>
  </div>
</template>

<style scoped>
.chart svg {
  width: 100%;
  height: auto;
  display: block;
}
</style>
