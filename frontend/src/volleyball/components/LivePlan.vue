<script setup lang="ts">
// The court seen from above while the video plays: each player a dot in their team's colour, the ball when its
// flight is known (the higher, the bigger), and optionally the touches of the rally joined by numbered arrows.
import { computed } from 'vue'
import type { CourtSize, ShownFrame, Team, TeamSaid, Touch } from '../lib/api'
import { teamColour } from '../lib/format'
import CourtPlan from './CourtPlan.vue'

const props = defineProps<{
  frame: ShownFrame | null
  court: CourtSize | null
  teams: Record<Team, TeamSaid>
  /** the touches of the rally on screen, drawn up to `now` */
  touches?: Touch[]
  now?: number
}>()
const length = computed(() => props.court?.length ?? 18)
const width = computed(() => props.court?.width ?? 9)
const short = (id: string) => id.replace(/^[AB]/, '')
const path = computed(() => {
  const seen = (props.touches || []).filter(
    (x) => x.x != null && x.y != null && (props.now == null || x.t <= props.now),
  )
  return seen.map((x, k) => ({ k: k + 1, x: x.y as number, y: x.x as number, team: x.team, next: seen[k + 1] }))
})
</script>

<template>
  <CourtPlan :length="length" :width="width" :attack="court ? court.attack_line : 3" :margin="3">
    <defs>
      <marker id="vb-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M0 0 L10 5 L0 10 Z" fill="#fff36b" />
      </marker>
    </defs>
    <g v-if="path.length" class="path">
      <template v-for="p in path" :key="'l' + p.k">
        <line
          v-if="p.next && p.next.x != null && p.next.y != null"
          :x1="p.x"
          :y1="p.y"
          :x2="p.next.y"
          :y2="p.next.x"
          marker-end="url(#vb-arrow)"
        />
      </template>
      <g v-for="p in path" :key="'n' + p.k">
        <circle :cx="p.x" :cy="p.y" r="0.42" :fill="teamColour(teams, p.team)" />
        <text :x="p.x" :y="p.y">{{ p.k }}</text>
      </g>
    </g>
    <g v-if="frame" class="players">
      <template v-for="p in frame.players" :key="p.id">
        <g v-if="p.court" :class="{ est: p.est }">
          <circle :cx="p.court[1]" :cy="p.court[0]" r="0.5" :fill="teamColour(teams, p.team)" />
          <text :x="p.court[1]" :y="p.court[0]">{{ short(p.id) }}</text>
        </g>
      </template>
      <circle
        v-if="frame.ballCourt"
        class="ball"
        :cx="frame.ballCourt[1]"
        :cy="frame.ballCourt[0]"
        :r="0.22 + Math.min(0.3, Math.max(0, frame.ballCourt[2]) * 0.06)"
      />
    </g>
  </CourtPlan>
</template>

<style scoped>
.players circle {
  stroke: #04121c;
  stroke-width: 0.08;
}
.players text,
.path text {
  font-size: 0.55px;
  font-weight: 700;
  fill: #04121c;
  text-anchor: middle;
  dominant-baseline: central;
}
/* not seen on this frame: placed between the frames around it */
.players .est {
  opacity: 0.6;
}
.players .ball {
  fill: #fff36b;
  stroke: #04121c;
  stroke-width: 0.06;
}
.path line {
  stroke: #fff36b;
  stroke-width: 0.1;
  opacity: 0.85;
}
.path circle {
  stroke: #fff36b;
  stroke-width: 0.07;
}
</style>
