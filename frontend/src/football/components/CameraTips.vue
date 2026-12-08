<script setup lang="ts">
// Where to put the cameras: two set-ups drawn on a pitch seen from above (what each camera sees in light), and
// the few rules that make the analysis work.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'

interface Cam {
  x: number
  y: number
  /** direction it looks at, degrees */
  a: number
  /** angle it sees, degrees */
  spread: number
}

const { t } = useI18n()
const SETUPS: Record<'one' | 'two', Cam[]> = {
  one: [{ x: 200, y: 214, a: -90, spread: 70 }],
  // opposite corners: each touchline has a camera near it, and a player hidden from one is seen from the other side
  two: [
    { x: 26, y: 214, a: -38, spread: 64 },
    { x: 374, y: 6, a: 142, spread: 64 },
  ],
}
const setup = ref<keyof typeof SETUPS>('two')
const cone = (c: Cam) => {
  const r = 300
  const a1 = ((c.a - c.spread / 2) * Math.PI) / 180
  const a2 = ((c.a + c.spread / 2) * Math.PI) / 180
  return `M${c.x},${c.y} L${c.x + r * Math.cos(a1)},${c.y + r * Math.sin(a1)} L${c.x + r * Math.cos(a2)},${c.y + r * Math.sin(a2)} Z`
}
const RULES = ['fixed', 'high', 'whole', 'light', 'definition', 'sound']
</script>

<template>
  <div class="tips">
    <div class="seg" role="group" :aria-label="t('football.tips.setup')">
      <button v-for="(_, k) in SETUPS" :key="k" type="button" :class="{ on: setup === k }" @click="setup = k">
        {{ t(`football.tips.${k}.label`) }}
      </button>
    </div>
    <svg viewBox="0 -8 400 238" role="img" :aria-label="t(`football.tips.${setup}.label`)">
      <defs>
        <clipPath id="tip-pitch"><rect x="20" y="20" width="360" height="180" rx="4" /></clipPath>
      </defs>
      <rect x="20" y="20" width="360" height="180" rx="4" fill="#1d6a3f" />
      <g clip-path="url(#tip-pitch)">
        <path v-for="(c, k) in SETUPS[setup]" :key="k" :d="cone(c)" fill="#fff6c9" fill-opacity="0.22" />
      </g>
      <g fill="none" stroke="#ffffff" stroke-opacity="0.8" stroke-width="1.4">
        <rect x="20" y="20" width="360" height="180" rx="4" />
        <line x1="200" y1="20" x2="200" y2="200" />
        <circle cx="200" cy="110" r="26" />
        <rect x="12" y="92" width="8" height="36" />
        <rect x="380" y="92" width="8" height="36" />
      </g>
      <g v-for="(c, k) in SETUPS[setup]" :key="`c${k}`" :transform="`translate(${c.x} ${c.y})`">
        <circle r="11" fill="#ffb547" stroke="#0b0b0b" stroke-opacity="0.4" />
        <path d="M-5,-3 h7 v6 h-7 z M2,-1 l4,-2 v6 l-4,-2 z" fill="#0b0b0b" />
      </g>
    </svg>
    <p class="setup">{{ t(`football.tips.${setup}.text`) }}</p>
    <p class="venue small muted">{{ t('football.tips.venue') }}</p>
    <ul class="rules">
      <li v-for="r in RULES" :key="r">{{ t(`football.tips.rules.${r}`) }}</li>
    </ul>
  </div>
</template>

<style scoped>
.tips {
  display: grid;
  gap: 10px;
}
svg {
  width: 100%;
  max-width: 460px;
  height: auto;
  display: block;
}
.setup {
  font-size: 14px;
}
.rules {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 4px;
  color: var(--muted);
  font-size: 13.5px;
}
</style>
