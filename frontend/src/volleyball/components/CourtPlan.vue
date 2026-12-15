<script setup lang="ts">
// A plan of the volleyball court, drawn lying down: end A on the left, end B on the right, the net in the
// middle. What is drawn in the default slot uses the plan's own units, metres: svg x = along the court (the
// plan's y, 0 at end A), svg y = across it (the plan's x, 0 on the left sideline as seen from end A, so at the
// top). `margin`: how much of the free zone is shown around the court.
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{
    length?: number
    width?: number
    /** metres from the net to each attack line; null on a beach court */
    attack?: number | null
    margin?: number
    /** the teams' names printed behind their end, with their colour */
    ends?: { A: { name: string; color: string }; B: { name: string; color: string } } | null
    /** when the teams have changed ends: A on the right */
    swapped?: boolean
  }>(),
  { length: 18, width: 9, attack: 3, margin: 2, ends: null, swapped: false },
)
const box = computed(
  () => `${-props.margin} ${-props.margin} ${props.length + 2 * props.margin} ${props.width + 2 * props.margin}`,
)
const net = computed(() => props.length / 2)
const left = computed(() => (props.swapped ? 'B' : 'A'))
const right = computed(() => (props.swapped ? 'A' : 'B'))
</script>

<template>
  <svg class="court-plan" :viewBox="box" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
    <rect class="free" :x="-margin" :y="-margin" :width="length + 2 * margin" :height="width + 2 * margin" rx="0.4" />
    <rect class="floor" x="0" y="0" :width="length" :height="width" />
    <template v-if="attack != null">
      <rect class="front" :x="net - attack" y="0" :width="attack * 2" :height="width" />
      <path class="line" :d="`M${net - attack} 0 V${width} M${net + attack} 0 V${width}`" />
    </template>
    <rect class="line" x="0" y="0" :width="length" :height="width" fill="none" />
    <path class="net" :d="`M${net} ${-margin * 0.45} V${width + margin * 0.45}`" />
    <template v-if="ends">
      <text class="end" :transform="`translate(${-margin * 0.5} ${width / 2}) rotate(-90)`" :fill="ends[left].color">
        {{ ends[left].name }}
      </text>
      <text
        class="end"
        :transform="`translate(${length + margin * 0.5} ${width / 2}) rotate(90)`"
        :fill="ends[right].color"
      >
        {{ ends[right].name }}
      </text>
    </template>
    <slot />
  </svg>
</template>

<style scoped>
.court-plan {
  display: block;
  width: 100%;
  height: auto;
  font-family: var(--font);
}
.free {
  fill: #12303a;
}
.floor {
  fill: #b9673a;
}
.front {
  fill: #a9552b;
}
.line {
  stroke: #f2f6f2;
  stroke-width: 0.08;
  fill: none;
}
.net {
  stroke: #e8eef4;
  stroke-width: 0.14;
  stroke-dasharray: 0.3 0.18;
}
.end {
  font-size: 0.75px;
  font-weight: 700;
  text-anchor: middle;
  dominant-baseline: middle;
}
</style>
