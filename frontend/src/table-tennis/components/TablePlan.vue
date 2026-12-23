<script setup lang="ts">
// The table seen from above, in metres. Standing: end 0 at the bottom; lying: end 0 on the left (a camera at the side
// of the table). `half`: one half only, as the player who defends it sees it, the net at the top. What is drawn on it
// comes in the default slot, given `at` to place table metres in the drawing.
import { computed } from 'vue'
import { LENGTH, NET_Y, own, POST_OUT, WIDTH, lines } from '../lib/table'

const props = withDefaults(defineProps<{ lying?: boolean; half?: boolean; margin?: number; label?: string }>(), {
  lying: false,
  half: false,
  margin: 0.28,
  label: '',
})
function at(x: number, y: number): { x: number; y: number } {
  if (props.half) {
    const o = own(x, y)
    return { x: o.across, y: o.deep }
  }
  return props.lying ? { x: y, y: x } : { x, y: LENGTH - y }
}
const box = computed(() => {
  const m = props.margin
  if (props.half) return `${-m} ${-0.12} ${WIDTH + 2 * m} ${NET_Y + 0.12 + m * 0.6}`
  if (props.lying) return `${-m} ${-m} ${LENGTH + 2 * m} ${WIDTH + 2 * m}`
  return `${-m} ${-m} ${WIDTH + 2 * m} ${LENGTH + 2 * m}`
})
const surface = computed(() =>
  props.half ? { w: WIDTH, h: NET_Y } : props.lying ? { w: LENGTH, h: WIDTH } : { w: WIDTH, h: LENGTH },
)
const drawn = computed(() => {
  if (props.half)
    return [
      { a: { x: 0, y: NET_Y }, b: { x: WIDTH, y: NET_Y }, kind: 'edge' },
      { a: { x: 0, y: 0 }, b: { x: 0, y: NET_Y }, kind: 'edge' },
      { a: { x: WIDTH, y: 0 }, b: { x: WIDTH, y: NET_Y }, kind: 'edge' },
      { a: { x: WIDTH / 2, y: 0 }, b: { x: WIDTH / 2, y: NET_Y }, kind: 'middle' },
      { a: { x: -POST_OUT, y: 0 }, b: { x: WIDTH + POST_OUT, y: 0 }, kind: 'net' },
    ]
  return lines().map((l) => ({
    a: l.net ? at(-POST_OUT, NET_Y) : at(...l.a),
    b: l.net ? at(WIDTH + POST_OUT, NET_Y) : at(...l.b),
    kind: l.net ? 'net' : l.a[0] === WIDTH / 2 ? 'middle' : 'edge',
  }))
})
</script>

<template>
  <svg class="table-plan" :viewBox="box" preserveAspectRatio="xMidYMid meet" role="img" :aria-label="label">
    <rect x="0" y="0" :width="surface.w" :height="surface.h" class="surface" />
    <line v-for="(l, i) in drawn" :key="i" :x1="l.a.x" :y1="l.a.y" :x2="l.b.x" :y2="l.b.y" :class="l.kind" />
    <slot :at="at" />
  </svg>
</template>

<style scoped>
.table-plan {
  width: 100%;
  height: auto;
  max-height: 72vh;
  display: block;
}
.surface {
  fill: #17456b;
}
.edge {
  stroke: #e8eef4;
  stroke-width: 0.02;
  stroke-linecap: square;
}
.middle {
  stroke: #e8eef4;
  stroke-width: 0.006;
  opacity: 0.6;
}
.net {
  stroke: #9fb4c6;
  stroke-width: 0.022;
}
</style>
