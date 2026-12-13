<script setup lang="ts">
// A shot seen from above, the goal at the bottom as the goalkeeper's camera sees it: where the ball was struck
// from, the angle the two posts make from there, its bisector, and where the goalkeeper stood.
import { computed } from 'vue'
import type { Goal, Position } from '../lib/api'

const props = defineProps<{ goal: Goal; position: Position }>()

const view = computed(() => {
  const half = props.goal.width_m / 2
  const from = props.position.from || null
  const wide = Math.max(half + 1.5, Math.abs(props.position.x_m) + 1, from ? Math.abs(from.x_m) + 1 : 0)
  const deep = Math.max(5, props.position.depth_m + 1.5, from ? from.y_m + 1 : 0)
  const scale = 300 / (2 * wide)
  const at = (x: number, y: number): [number, number] => [(x + wide) * scale, (deep - y) * scale + 8]
  const keeper = at(props.position.x_m, props.position.depth_m)
  const left = at(-half, 0)
  const right = at(half, 0)
  let ball: [number, number] | null = null
  let foot: [number, number] | null = null
  if (from) {
    ball = at(from.x_m, from.y_m)
    // the bisector meets the goal line where it splits it as the distances to the posts
    const dl = Math.hypot(from.x_m + half, from.y_m)
    const dr = Math.hypot(from.x_m - half, from.y_m)
    foot = at(-half + (2 * half * dl) / (dl + dr), 0)
  }
  const area = props.goal.area_m
    ? [at(-half - props.goal.area_m[1], 0), at(-half - props.goal.area_m[1], props.goal.area_m[0])].concat([
        at(half + props.goal.area_m[1], props.goal.area_m[0]),
        at(half + props.goal.area_m[1], 0),
      ])
    : null
  return {
    width: 300,
    height: deep * scale + 20,
    keeper,
    left,
    right,
    ball,
    foot,
    area,
    line: [at(-wide, 0), at(wide, 0)],
  }
})
const points = (list: [number, number][]) => list.map((p) => p.join(',')).join(' ')
</script>

<template>
  <svg :viewBox="`0 0 ${view.width} ${view.height}`" class="angle" role="img">
    <polyline v-if="view.area" :points="points(view.area)" class="paint" />
    <line :x1="view.line[0][0]" :y1="view.line[0][1]" :x2="view.line[1][0]" :y2="view.line[1][1]" class="paint" />
    <template v-if="view.ball && view.foot">
      <polygon :points="points([view.ball, view.left, view.right])" class="cone" />
      <line :x1="view.ball[0]" :y1="view.ball[1]" :x2="view.foot[0]" :y2="view.foot[1]" class="bisector" />
      <circle :cx="view.ball[0]" :cy="view.ball[1]" r="5" class="ball" />
    </template>
    <line :x1="view.left[0]" :y1="view.left[1]" :x2="view.right[0]" :y2="view.right[1]" class="mouth" />
    <circle :cx="view.left[0]" :cy="view.left[1]" r="3.5" class="post" />
    <circle :cx="view.right[0]" :cy="view.right[1]" r="3.5" class="post" />
    <circle :cx="view.keeper[0]" :cy="view.keeper[1]" r="6.5" class="keeper" />
  </svg>
</template>

<style scoped>
.angle {
  width: 100%;
  max-width: 300px;
  background: rgba(92, 242, 166, 0.05);
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
.paint {
  fill: none;
  stroke: rgba(255, 255, 255, 0.35);
  stroke-width: 1.2;
}
.mouth {
  stroke: #fff;
  stroke-width: 3;
}
.post {
  fill: #fff;
}
.cone {
  fill: rgba(255, 181, 71, 0.14);
  stroke: rgba(255, 181, 71, 0.5);
  stroke-width: 1;
}
.bisector {
  stroke: var(--orange);
  stroke-width: 1.4;
  stroke-dasharray: 5 4;
}
.ball {
  fill: var(--orange);
}
.keeper {
  fill: var(--accent);
  stroke: #04121c;
  stroke-width: 1.5;
}
</style>
