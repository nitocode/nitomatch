<script setup lang="ts">
// How each player's time splits between speed zones (walk, jog, run, sprint): one segmented bar per player, the
// share of each zone, an ordered ramp (the fastest stands out), 2px gaps, a legend, a tooltip per part.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { clock } from '../lib/format'
import { theme, type Theme } from '../lib/theme'
import { useWidth } from '../lib/width'

export interface ZoneRow {
  id: string
  label: string
  /** seconds in each zone, slowest first */
  zones: number[]
}

const props = defineProps<{ rows: ZoneRow[]; look?: Theme }>()
const { t } = useI18n()
const svg = ref<SVGSVGElement | null>(null)
const box = ref<HTMLElement | null>(null)
defineExpose({ svg })

/** the four zones of the engine (stats.py), slowest first, with their speeds */
const ZONES = [
  { id: 'walk', range: '< 7 km/h' },
  { id: 'jog', range: '7–15' },
  { id: 'run', range: '15–18' },
  { id: 'sprint', range: '> 18 km/h' },
]
const c = computed(() => props.look ?? theme.value)
const width = useWidth(box)
const ROW = 30
const BAR = 18
const GAP = 2
const W = computed(() => width.value)
const LABEL = computed(() => (width.value < 480 ? 86 : 118))
const TOP = computed(() => (width.value < 480 ? 54 : 34)) // the legend takes two lines on a phone
const sum = (a: number[]) => a.reduce((s, v) => s + v, 0) || 1
const items = computed(() =>
  props.rows
    .filter((r) => r.zones?.some((z) => z > 0))
    .sort((a, b) => (b.zones[3] + b.zones[2]) / sum(b.zones) - (a.zones[3] + a.zones[2]) / sum(a.zones)),
)
const height = computed(() => TOP.value + items.value.length * ROW + 8)

interface Part {
  k: number
  x: number
  w: number
  share: number
  seconds: number
}
function parts(r: ZoneRow): Part[] {
  const total = sum(r.zones)
  const span = W.value - LABEL.value - 8
  let x = LABEL.value
  return r.zones
    .map((s, k) => {
      const w = (s / total) * span
      const part = { k, x, w: Math.max(0, w - GAP), share: s / total, seconds: s }
      x += w
      return part
    })
    .filter((p) => p.w > 0.5)
}
const legendX = (k: number) => (width.value < 480 ? 8 + (k % 2) * 150 : LABEL.value + k * 125)
const legendY = (k: number) => (width.value < 480 ? 6 + Math.floor(k / 2) * 20 : 6)
const zoneName = (k: number) => (ZONES[k] ? t(`football.zones.${ZONES[k].id}`) : String(k))
const tip = ref<{ x: number; y: number; text: string } | null>(null)
const show = (e: MouseEvent, r: ZoneRow, p: Part) => {
  tip.value = {
    x: e.clientX + 12,
    y: e.clientY + 12,
    text: `${r.label}\n${zoneName(p.k)} (${ZONES[p.k]?.range ?? ''}): ${Math.round(p.share * 100)} % · ${clock(p.seconds)}`,
  }
}
</script>

<template>
  <div ref="box" class="chart">
    <svg
      ref="svg"
      :viewBox="`0 0 ${W} ${height}`"
      role="img"
      :aria-label="t('football.chart.zones')"
      font-family="Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    >
      <g font-size="12" :fill="c.ink2">
        <template v-for="(z, k) in ZONES" :key="z.id">
          <rect :x="legendX(k)" :y="legendY(k)" width="12" height="12" rx="3" :fill="c.zones[k]" />
          <text :x="legendX(k) + 18" :y="legendY(k) + 10">{{ zoneName(k) }} {{ z.range }}</text>
        </template>
      </g>
      <g v-for="(r, i) in items" :key="r.id">
        <text :x="LABEL - 8" :y="TOP + i * ROW + BAR / 2 + 4" text-anchor="end" font-size="13" :fill="c.ink">
          {{ r.label.length > 12 ? r.label.slice(0, 11) + '…' : r.label }}
        </text>
        <rect
          v-for="p in parts(r)"
          :key="p.k"
          :x="p.x"
          :y="TOP + i * ROW"
          :width="p.w"
          :height="BAR"
          rx="4"
          :fill="c.zones[p.k]"
          @mousemove="show($event, r, p)"
          @mouseleave="tip = null"
        />
      </g>
    </svg>
    <div v-if="tip" class="tooltip" :style="{ left: tip.x + 'px', top: tip.y + 'px', whiteSpace: 'pre-line' }">
      {{ tip.text }}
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
