<script setup lang="ts">
// Players ranked on one stat: horizontal bars from one baseline, the team as the colour (legend above), the value
// at the tip, a tooltip on hover. Real colours in the SVG so the exported image looks the same.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { metricLabel, withUnit, type Metric } from '../lib/format'
import { theme, type Theme } from '../lib/theme'
import { useWidth } from '../lib/width'

export interface BarRow {
  id: string
  label: string
  value: number | null
  team: string | null
}

const props = defineProps<{
  rows: BarRow[]
  teams: { id: string; name: string | null }[]
  metric: Metric
  /** the colours to draw with (the report is always light); the app's by default */
  look?: Theme
}>()
const { t } = useI18n()
const svg = ref<SVGSVGElement | null>(null)
const box = ref<HTMLElement | null>(null)
defineExpose({ svg })

const c = computed(() => props.look ?? theme.value)
const width = useWidth(box)
const ROW = 30
const BAR = 18
const TOP = 34
const W = computed(() => width.value)
const LABEL = computed(() => (width.value < 480 ? 86 : 118))
const VALUE = computed(() => (width.value < 480 ? 70 : 86))
const sorted = computed(() =>
  props.rows.filter((r): r is BarRow & { value: number } => r.value != null).sort((a, b) => b.value - a.value),
)
const max = computed(() => Math.max(1e-9, ...sorted.value.map((r) => r.value)))
const height = computed(() => TOP + sorted.value.length * ROW + 8)
const colourOf = (team: string | null) => {
  const k = props.teams.findIndex((x) => x.id === team)
  return k >= 0 ? c.value.series[k] : c.value.muted
}
const length = (v: number) => Math.max(2, (v / max.value) * (W.value - LABEL.value - VALUE.value))
// a bar from the baseline, square there, rounded (4px) at its data end
const bar = (v: number, y: number) => {
  const w = length(v)
  const r = Math.min(4, w / 2)
  const x = LABEL.value
  return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + BAR - r} Q${x + w},${y + BAR} ${x + w - r},${y + BAR} H${x} Z`
}
const tip = ref<{ x: number; y: number; text: string } | null>(null)
const show = (e: MouseEvent, r: BarRow) => {
  const team = props.teams.find((x) => x.id === r.team)?.name || t('football.noTeam')
  tip.value = {
    x: e.clientX + 12,
    y: e.clientY + 12,
    text: `${r.label} · ${team}\n${metricLabel(props.metric.key)}: ${withUnit(r.value, props.metric)}`,
  }
}
</script>

<template>
  <div ref="box" class="chart">
    <svg
      ref="svg"
      :viewBox="`0 0 ${W} ${height}`"
      role="img"
      :aria-label="t('football.chart.perPlayer', { metric: metricLabel(metric.key) })"
      font-family="Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    >
      <g font-size="12" :fill="c.ink2">
        <template v-for="(team, k) in teams" :key="team.id">
          <rect :x="LABEL + k * 130" y="6" width="12" height="12" rx="3" :fill="c.series[k]" />
          <text :x="LABEL + k * 130 + 18" y="16">{{ team.name }}</text>
        </template>
      </g>
      <line :x1="LABEL" :x2="LABEL" :y1="TOP - 4" :y2="height - 4" :stroke="c.axis" stroke-width="1" />
      <g v-for="(r, i) in sorted" :key="r.id" @mousemove="show($event, r)" @mouseleave="tip = null">
        <rect :x="0" :y="TOP + i * ROW - 4" :width="W" :height="ROW" fill="transparent" />
        <text :x="LABEL - 8" :y="TOP + i * ROW + BAR / 2 + 4" text-anchor="end" font-size="13" :fill="c.ink">
          {{ r.label.length > 12 ? r.label.slice(0, 11) + '…' : r.label }}
        </text>
        <path :d="bar(r.value, TOP + i * ROW)" :fill="colourOf(r.team)" />
        <text :x="LABEL + length(r.value) + 6" :y="TOP + i * ROW + BAR / 2 + 4" font-size="12" :fill="c.ink2">
          {{ withUnit(r.value, metric) }}
        </text>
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
