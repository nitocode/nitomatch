<script setup lang="ts">
// Every shot of the session seen from above, the goal at the bottom: where it was struck from, joined to where
// the goalkeeper stood at that moment. Green: saved; red: goal; orange: still to confirm.
import { computed } from 'vue'
import type { Action, Goal } from '../lib/api'

const props = defineProps<{ goal: Goal; actions: Action[] }>()

const view = computed(() => {
  const half = props.goal.width_m / 2
  const placed = props.actions.filter((a) => a.position && !a.ignored && !a.replay_of)
  let wide = half + 2
  let deep = 6
  for (const a of placed) {
    const p = a.position!
    wide = Math.max(wide, Math.abs(p.x_m) + 1, p.from ? Math.abs(p.from.x_m) + 1 : 0)
    deep = Math.max(deep, p.depth_m + 1, p.from ? p.from.y_m + 1 : 0)
  }
  const scale = 420 / (2 * wide)
  const at = (x: number, y: number): [number, number] => [(x + wide) * scale, (deep - y) * scale + 8]
  const area = props.goal.area_m
    ? [
        at(-half - props.goal.area_m[1], 0),
        at(-half - props.goal.area_m[1], props.goal.area_m[0]),
        at(half + props.goal.area_m[1], props.goal.area_m[0]),
        at(half + props.goal.area_m[1], 0),
      ]
    : null
  const box = props.goal.box_m
    ? [
        at(-half - props.goal.box_m[1], 0),
        at(-half - props.goal.box_m[1], props.goal.box_m[0]),
        at(half + props.goal.box_m[1], props.goal.box_m[0]),
        at(half + props.goal.box_m[1], 0),
      ]
    : null
  return {
    width: 420,
    height: deep * scale + 20,
    left: at(-half, 0),
    right: at(half, 0),
    line: [at(-wide, 0), at(wide, 0)],
    area,
    box,
    spot: props.goal.spot_m ? at(0, props.goal.spot_m) : null,
    shots: placed.map((a) => ({
      id: a.id,
      tone: a.outcome === 'save' ? 'good' : a.outcome === 'goal' ? 'bad' : 'ask',
      keeper: at(a.position!.x_m, a.position!.depth_m),
      ball: a.position!.from ? at(a.position!.from.x_m, a.position!.from.y_m) : null,
    })),
  }
})
const points = (list: [number, number][]) => list.map((p) => p.join(',')).join(' ')
</script>

<template>
  <svg :viewBox="`0 0 ${view.width} ${view.height}`" class="placement" role="img">
    <polyline v-if="view.box" :points="points(view.box)" class="paint" />
    <polyline v-if="view.area" :points="points(view.area)" class="paint" />
    <circle v-if="view.spot" :cx="view.spot[0]" :cy="view.spot[1]" r="2" class="spot" />
    <line :x1="view.line[0][0]" :y1="view.line[0][1]" :x2="view.line[1][0]" :y2="view.line[1][1]" class="paint" />
    <g v-for="s in view.shots" :key="s.id" :class="s.tone">
      <template v-if="s.ball">
        <line :x1="s.ball[0]" :y1="s.ball[1]" :x2="s.keeper[0]" :y2="s.keeper[1]" class="link" />
        <circle :cx="s.ball[0]" :cy="s.ball[1]" r="3.5" class="ball" />
      </template>
      <circle :cx="s.keeper[0]" :cy="s.keeper[1]" r="5" class="keeper" />
    </g>
    <line :x1="view.left[0]" :y1="view.left[1]" :x2="view.right[0]" :y2="view.right[1]" class="mouth" />
  </svg>
</template>

<style scoped>
.placement {
  width: 100%;
  max-width: 460px;
  background: rgba(92, 242, 166, 0.05);
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
.paint {
  fill: none;
  stroke: rgba(255, 255, 255, 0.3);
  stroke-width: 1.2;
}
.spot {
  fill: rgba(255, 255, 255, 0.5);
}
.mouth {
  stroke: #fff;
  stroke-width: 3.5;
}
.link {
  stroke-width: 1;
  stroke-dasharray: 3 3;
  opacity: 0.6;
}
.good .link,
.good .ball {
  stroke: var(--accent-2);
}
.bad .link,
.bad .ball {
  stroke: var(--danger);
}
.ask .link,
.ask .ball {
  stroke: var(--orange);
}
.ball {
  fill: none;
  stroke-width: 1.5;
}
.keeper {
  stroke: #04121c;
  stroke-width: 1;
}
.good .keeper {
  fill: var(--accent-2);
}
.bad .keeper {
  fill: var(--danger);
}
.ask .keeper {
  fill: var(--orange);
}
</style>
