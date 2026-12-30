<script setup lang="ts">
// A tennis court seen from above, end A (the camera's) at the bottom, in metres; what is drawn on it comes in the
// default slot, given `x` and `y` to place court metres in the drawing.
import { computed } from 'vue'
import { court } from '../lib/court'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const { LENGTH, WIDTH, lines } = court(padel)

const props = withDefaults(defineProps<{ margin?: number; back?: number; half?: 'A' | 'B' | null }>(), {
  margin: 3,
  back: 5,
  half: null,
})

const box = computed(() => {
  const x0 = -props.margin
  const w = WIDTH + 2 * props.margin
  if (props.half === 'A') return { x0, y0: LENGTH / 2 - 0.5, w, h: LENGTH / 2 + props.back + 0.5 }
  if (props.half === 'B') return { x0, y0: -props.back, w, h: LENGTH / 2 + props.back + 0.5 }
  return { x0, y0: -props.back, w, h: LENGTH + 2 * props.back }
})
const x = (v: number) => v
const y = (v: number) => LENGTH - v
const drawn = lines()
</script>

<template>
  <svg class="court-plan" :viewBox="`${box.x0} ${box.y0} ${box.w} ${box.h}`" preserveAspectRatio="xMidYMid meet">
    <rect :x="box.x0" :y="box.y0" :width="box.w" :height="box.h" class="ground" />
    <rect :x="0" :y="0" :width="WIDTH" :height="LENGTH" class="surface" />
    <line
      v-for="(l, i) in drawn"
      :key="i"
      :x1="x(l.a[0])"
      :y1="y(l.a[1])"
      :x2="x(l.b[0])"
      :y2="y(l.b[1])"
      :class="l.net ? 'net' : 'paint'"
    />
    <slot :x="x" :y="y" />
  </svg>
</template>

<style scoped>
.court-plan {
  width: 100%;
  height: auto;
  max-height: 72vh;
  display: block;
}
.ground {
  fill: #1d4a3a;
}
.surface {
  fill: #2a5d8f;
}
.paint {
  stroke: #f4f7fa;
  stroke-width: 0.07;
}
.net {
  stroke: #e8eef4;
  stroke-width: 0.12;
  stroke-dasharray: 0.25 0.12;
}
</style>
