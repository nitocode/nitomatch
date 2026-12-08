<script setup lang="ts">
// The match as it went: completed passes in each stretch (team A above the line, team B below), shots and goals
// on their team's side (filled = on target, ring = off target, big with a ball = goal). Click a mark: the video.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { MatchEvent } from '../lib/api'
import { clock } from '../lib/format'
import { theme, type Theme } from '../lib/theme'
import { useWidth } from '../lib/width'

const props = defineProps<{
  /** match.json events */
  events: MatchEvent[]
  teams: { id: string; name: string | null }[]
  /** seconds */
  duration: number
  /** player id -> short name */
  label: (id: string) => string
  look?: Theme
}>()
const emit = defineEmits<{ seek: [t: number] }>()
const { t } = useI18n()
const svg = ref<SVGSVGElement | null>(null)
const box = ref<HTMLElement | null>(null)
defineExpose({ svg })

const c = computed(() => props.look ?? theme.value)
const width = useWidth(box)
const W = computed(() => Math.max(300, width.value))
// from the top: legend, team A's shots, A's passes (up), the line, B's passes (down), B's shots, minutes, symbols
const L = 10
const R = 10
const MID = 112
const BAR = 50
const MARK = 74
const narrow = computed(() => W.value < 460) // a phone: the bars' meaning on its own line at the bottom
const H = computed(() => (narrow.value ? 256 : 238))
const bucket = computed(() => (props.duration <= 600 ? 30 : 60))
const n = computed(() => Math.max(1, Math.ceil(props.duration / bucket.value)))
const x = (s: number) => L + (s / Math.max(props.duration, 1)) * (W.value - L - R)
const side = (team: string | null | undefined) => props.teams.findIndex((x) => x.id === team)
const counts = computed(() => {
  const out = props.teams.slice(0, 2).map(() => Array<number>(n.value).fill(0))
  for (const e of props.events) {
    const k = side(e.team)
    if (e.type === 'pass' && e.success && k >= 0 && k < 2)
      out[k][Math.min(n.value - 1, Math.floor(e.t / bucket.value))]++
  }
  return out
})
const top = computed(() => Math.max(1, ...counts.value.flat()))
const marks = computed(() =>
  props.events
    .filter((e) => ['shot', 'goal'].includes(e.type) && side(e.team) >= 0 && side(e.team) < 2)
    .map((e) => ({ ...e, k: side(e.team) })),
)
const ticks = computed(() => {
  const step = props.duration <= 600 ? 60 : props.duration <= 2400 ? 300 : 600
  const out: number[] = []
  for (let s = 0; s <= props.duration; s += step) out.push(s)
  return out
})
const barW = computed(() => Math.max(2, x(bucket.value) - x(0) - 2))
const markY = (k: number) => (k === 0 ? MID - MARK : MID + MARK)
const tip = ref<{ x: number; y: number; text: string } | null>(null)
const hover = (e: MouseEvent, text: string) => {
  tip.value = { x: e.clientX + 12, y: e.clientY + 12, text }
}
const describe = (e: MatchEvent) => {
  const who = e.player ? props.label(e.player) : t('football.actionText.unknown')
  if (e.type === 'goal') {
    return (
      `${clock(e.t)} · ${t(e.own_goal ? 'football.actionText.ownGoal' : 'football.actionText.goal', { who })}` +
      (e.assist ? t('football.actionText.assist', { who: props.label(e.assist) }) : '')
    )
  }
  return `${clock(e.t)} · ${t(e.on_target ? 'football.actionText.shotOn' : 'football.actionText.shotOff', { who })}`
}
const passesTip = (k: number, i: number, v: number) =>
  `${clock(i * bucket.value)}–${clock((i + 1) * bucket.value)} · ${props.teams[k].name}: ${t('football.timeline.passes', v)}`
</script>

<template>
  <div ref="box" class="chart">
    <svg
      ref="svg"
      :viewBox="`0 0 ${W} ${H}`"
      role="img"
      :aria-label="t('football.timeline.title')"
      font-family="Bahnschrift, DIN Alternate, Segoe UI, system-ui, sans-serif"
    >
      <g font-size="12" :fill="c.ink2">
        <template v-for="(team, k) in teams.slice(0, 2)" :key="team.id">
          <rect :x="L + k * 130" y="4" width="12" height="12" rx="3" :fill="c.series[k]" />
          <text :x="L + k * 130 + 18" y="14">{{ team.name }}</text>
        </template>
        <text :x="narrow ? L : W - R" :y="narrow ? H - 24 : 14" :text-anchor="narrow ? 'start' : 'end'">
          {{ t('football.timeline.bars', { s: bucket }) }}
        </text>
      </g>
      <!-- passes: one bar per stretch, A up, B down, from the middle line -->
      <template v-for="(row, k) in counts" :key="k">
        <g v-for="(v, i) in row" :key="i" @mousemove="hover($event, passesTip(k, i, v))" @mouseleave="tip = null">
          <rect :x="x(i * bucket) + 1" :y="k === 0 ? MID - BAR : MID" :width="barW" :height="BAR" fill="transparent" />
          <rect
            v-if="v"
            :x="x(i * bucket) + 1"
            :y="k === 0 ? MID - 1 - (v / top) * BAR : MID + 1"
            :width="barW"
            :height="(v / top) * BAR"
            :rx="Math.min(4, barW / 2)"
            :fill="c.series[k]"
            opacity="0.55"
          />
        </g>
      </template>
      <line :x1="L" :x2="W - R" :y1="MID" :y2="MID" :stroke="c.axis" stroke-width="1" />
      <!-- shots and goals, on their team's side -->
      <g
        v-for="(e, i) in marks"
        :key="i"
        class="mark"
        @click="emit('seek', e.t)"
        @mousemove="hover($event, describe(e) + '\n' + t('football.clickForVideo'))"
        @mouseleave="tip = null"
      >
        <circle :cx="x(e.t)" :cy="markY(e.k)" r="12" fill="transparent" />
        <template v-if="e.type === 'goal'">
          <circle :cx="x(e.t)" :cy="markY(e.k)" r="9" :fill="c.series[e.k]" :stroke="c.surface" stroke-width="2" />
          <text :x="x(e.t)" :y="markY(e.k) + 4" font-size="11" text-anchor="middle">⚽</text>
          <line
            :x1="x(e.t)"
            :x2="x(e.t)"
            :y1="e.k === 0 ? MID - MARK + 10 : MID"
            :y2="e.k === 0 ? MID : MID + MARK - 10"
            :stroke="c.series[e.k]"
            stroke-width="2"
          />
        </template>
        <circle
          v-else
          :cx="x(e.t)"
          :cy="markY(e.k)"
          r="5"
          :fill="e.on_target ? c.series[e.k] : c.surface"
          :stroke="c.series[e.k]"
          stroke-width="2"
        />
      </g>
      <g font-size="11" :fill="c.ink2">
        <text
          v-for="tick in ticks"
          :key="tick"
          :x="x(tick)"
          :y="MID + MARK + 28"
          :text-anchor="tick === 0 ? 'start' : tick >= duration - 1 ? 'end' : 'middle'"
        >
          {{ Math.round(tick / 60) }}'
        </text>
      </g>
      <g font-size="12" :fill="c.ink2">
        <circle :cx="L + 5" :cy="H - 8" r="5" :fill="c.ink2" />
        <text :x="L + 16" :y="H - 4">{{ t('football.timeline.onTarget') }}</text>
        <circle :cx="L + 110" :cy="H - 8" r="4" fill="none" :stroke="c.ink2" stroke-width="2" />
        <text :x="L + 121" :y="H - 4">{{ t('football.timeline.offTarget') }}</text>
        <circle :cx="L + 228" :cy="H - 8" r="7" :fill="c.ink2" />
        <text :x="L + 228" :y="H - 4" font-size="9" text-anchor="middle">⚽</text>
        <text :x="L + 241" :y="H - 4">{{ t('football.timeline.goal') }}</text>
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
.mark {
  cursor: pointer;
}
</style>
