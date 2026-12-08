<script setup lang="ts">
// The match at a glance: score, possession, then each count team against team (a bar from the centre for each,
// as long as its share of the two). Real colours in the SVG so the exported image looks the same.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { PlayerStats, TeamStats } from '../lib/api'
import { num } from '../lib/format'
import { theme, type Theme } from '../lib/theme'
import { useWidth } from '../lib/width'

const props = defineProps<{
  /** match.json teams */
  teams: TeamStats[]
  /** match.json players (for the counts teams do not carry) */
  players: PlayerStats[]
  look?: Theme
}>()
const { t } = useI18n()
const svg = ref<SVGSVGElement | null>(null)
const box = ref<HTMLElement | null>(null)
defineExpose({ svg })

const c = computed(() => props.look ?? theme.value)
const width = useWidth(box)
const W = computed(() => Math.max(300, width.value))
const two = computed(() => props.teams.slice(0, 2))
const sum = (team: string, key: string) =>
  props.players.filter((p) => p.team === team).reduce((s, p) => s + (p.stats[key] || 0), 0)

interface Row {
  key: string
  a: number | null
  b: number | null
  unit?: string
}
const rows = computed<Row[]>(() => {
  const [a, b] = two.value
  const pct = (x: TeamStats) => (x.passes ? Math.round((100 * (x.passes_completed ?? 0)) / x.passes) : null)
  return [
    { key: 'shots', a: a.shots, b: b.shots },
    { key: 'shotsOnTarget', a: a.shots_on_target, b: b.shots_on_target },
    { key: 'passes', a: a.passes_completed, b: b.passes_completed },
    { key: 'passAccuracy', a: pct(a), b: pct(b), unit: ' %' },
    { key: 'interceptions', a: sum(a.id, 'interceptions'), b: sum(b.id, 'interceptions') },
    { key: 'saves', a: sum(a.id, 'saves'), b: sum(b.id, 'saves') },
  ]
})
const TOP = 112
const ROW = 46
const height = computed(() => TOP + rows.value.length * ROW + 8)
const mid = computed(() => W.value / 2)
const half = computed(() => W.value / 2 - 16)
const share = (v: number | null, w: number | null) => (v == null || w == null || v + w === 0 ? 0 : v / (v + w))
const possession = computed(() => two.value.map((x) => x.possession_share))
const show = (v: number | null | undefined, unit = '') => (v == null ? '–' : `${num(v, 0)}${unit}`)
const label = (r: Row) => t(`football.summary.${r.key}`)
const tip = ref<{ x: number; y: number; text: string } | null>(null)
const hover = (e: MouseEvent, text: string) => {
  tip.value = { x: e.clientX + 12, y: e.clientY + 12, text }
}
const pct = (v: number | null) => Math.round((v ?? 0) * 100)
</script>

<template>
  <div ref="box" class="chart">
    <svg
      v-if="two.length === 2"
      ref="svg"
      :viewBox="`0 0 ${W} ${height}`"
      role="img"
      :aria-label="`${two[0].name} ${two[0].goals} - ${two[1].goals} ${two[1].name}`"
      font-family="Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    >
      <!-- score -->
      <g :fill="c.ink">
        <circle :cx="16 + 6" cy="30" r="6" :fill="c.series[0]" />
        <text x="36" y="35" font-size="15" font-weight="600">{{ two[0].name }}</text>
        <circle :cx="W - 22" cy="30" r="6" :fill="c.series[1]" />
        <text :x="W - 36" y="35" font-size="15" font-weight="600" text-anchor="end">{{ two[1].name }}</text>
        <text :x="mid" y="42" font-size="34" font-weight="700" text-anchor="middle">
          {{ show(two[0].goals) }} – {{ show(two[1].goals) }}
        </text>
      </g>
      <!-- possession -->
      <g
        v-if="possession[0] != null"
        @mousemove="
          hover($event, `${t('football.summary.possession')}: ${pct(possession[0])} % – ${pct(possession[1])} %`)
        "
        @mouseleave="tip = null"
      >
        <text :x="mid" y="70" font-size="12" text-anchor="middle" :fill="c.ink2">
          {{ t('football.summary.possession') }}
        </text>
        <rect
          x="16"
          y="78"
          :width="Math.max(0, (W - 32) * (possession[0] ?? 0) - 1)"
          height="14"
          rx="4"
          :fill="c.series[0]"
        />
        <rect
          :x="16 + (W - 32) * (possession[0] ?? 0) + 1"
          y="78"
          :width="Math.max(0, (W - 32) * (possession[1] ?? 0) - 1)"
          height="14"
          rx="4"
          :fill="c.series[1]"
        />
        <text x="16" y="70" font-size="13" font-weight="600" :fill="c.ink">{{ pct(possession[0]) }} %</text>
        <text :x="W - 16" y="70" font-size="13" font-weight="600" text-anchor="end" :fill="c.ink">
          {{ pct(possession[1]) }} %
        </text>
      </g>
      <!-- team against team -->
      <g
        v-for="(r, i) in rows"
        :key="r.key"
        @mousemove="hover($event, `${label(r)}: ${show(r.a, r.unit)} – ${show(r.b, r.unit)}`)"
        @mouseleave="tip = null"
      >
        <rect x="0" :y="TOP + i * ROW - 14" :width="W" :height="ROW" fill="transparent" />
        <text x="16" :y="TOP + i * ROW + 4" font-size="15" font-weight="600" :fill="c.ink">
          {{ show(r.a, r.unit) }}
        </text>
        <text :x="mid" :y="TOP + i * ROW + 4" font-size="13" text-anchor="middle" :fill="c.ink2">{{ label(r) }}</text>
        <text :x="W - 16" :y="TOP + i * ROW + 4" font-size="15" font-weight="600" text-anchor="end" :fill="c.ink">
          {{ show(r.b, r.unit) }}
        </text>
        <rect :x="16" :y="TOP + i * ROW + 12" :width="W - 32" height="6" rx="3" :fill="c.grid" />
        <rect
          :x="mid - 1 - half * share(r.a, r.b)"
          :y="TOP + i * ROW + 12"
          :width="half * share(r.a, r.b)"
          height="6"
          rx="3"
          :fill="c.series[0]"
        />
        <rect
          :x="mid + 1"
          :y="TOP + i * ROW + 12"
          :width="half * share(r.b, r.a)"
          height="6"
          rx="3"
          :fill="c.series[1]"
        />
      </g>
    </svg>
    <div v-if="tip" class="tooltip" :style="{ left: tip.x + 'px', top: tip.y + 'px' }">{{ tip.text }}</div>
  </div>
</template>

<style scoped>
.chart svg {
  width: 100%;
  height: auto;
  display: block;
}
</style>
