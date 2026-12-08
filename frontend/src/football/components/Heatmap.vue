<script setup lang="ts">
// Where a player spent their time: the pitch from above, each 1 m cell coloured by the share of time spent there
// (one ramp: little -> a lot; time in goal left out, as in match.json). Hover a cell for its share.
import { onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { topView, type TopView } from '../lib/pitch'
import { DARK, rampColour, theme, type Theme } from '../lib/theme'

const props = withDefaults(
  defineProps<{
    /** rows along y, one value per cell along x (match.json heatmap.share) */
    share: number[][] | null | undefined
    pitch: { length_m: number; width_m: number; goal_width_m?: number } | null | undefined
    width?: number
    /** the colours to draw with (the report is always light); the app's by default */
    look?: Theme
  }>(),
  { width: 640 },
)
const { t } = useI18n()
const canvas = ref<HTMLCanvasElement | null>(null)
defineExpose({ canvas })
let view: TopView | null = null
const colours = () => props.look ?? theme.value ?? DARK

function draw() {
  if (!canvas.value || !props.pitch) return
  view = topView({
    length: props.pitch.length_m,
    width: props.pitch.width_m,
    goal: props.pitch.goal_width_m,
    widthPx: props.width,
  })
  const c = canvas.value
  c.width = view.width
  c.height = view.height
  const ctx = c.getContext('2d')!
  const look = colours()
  view.drawPitch(ctx, { grass: look.surface, lines: look.surface, camera: false })
  const grid = props.share || []
  const top = Math.max(1e-9, ...grid.flat())
  const v0 = view
  grid.forEach((row, j) =>
    row.forEach((v, i) => {
      if (v <= 0) return
      const [x0, y0] = v0.px(i, j)
      const [x1, y1] = v0.px(i + 1, j + 1)
      ctx.fillStyle = rampColour(look, v / top)
      ctx.fillRect(Math.min(x0, x1) + 0.5, Math.min(y0, y1) + 0.5, Math.abs(x1 - x0) - 1, Math.abs(y1 - y0) - 1)
    }),
  )
  view.drawPitch(ctx, { fill: false, lines: look.ink2, camera: false }) // the lines over the cells
}
onMounted(draw)
watch(() => [props.share, props.pitch, props.width, props.look, theme.value], draw, { deep: true })

const tip = ref<{ x: number; y: number; text: string } | null>(null)
function move(e: MouseEvent) {
  if (!view || !props.share || !canvas.value) return
  const box = canvas.value.getBoundingClientRect()
  const px = ((e.clientX - box.left) / box.width) * view.width
  const py = ((e.clientY - box.top) / box.height) * view.height
  const i = Math.floor((px - view.margin) / view.scale)
  const j = Math.floor((py - view.margin) / view.scale)
  const v = props.share[j]?.[i]
  tip.value =
    v == null
      ? null
      : { x: e.clientX + 12, y: e.clientY + 12, text: t('football.heat.here', { pct: (v * 100).toFixed(1) }) }
}
</script>

<template>
  <div class="heat">
    <canvas
      ref="canvas"
      role="img"
      :aria-label="t('football.heat.title')"
      @mousemove="move"
      @mouseleave="tip = null"
    ></canvas>
    <div class="legend">
      <small>{{ t('football.heat.little') }}</small>
      <span class="ramp" :style="{ background: `linear-gradient(90deg, ${colours().ramp.join(',')})` }"></span>
      <small>{{ t('football.heat.much') }}</small>
    </div>
    <div v-if="tip" class="tooltip" :style="{ left: tip.x + 'px', top: tip.y + 'px' }">{{ tip.text }}</div>
  </div>
</template>

<style scoped>
canvas {
  width: 100%;
  height: auto;
  display: block;
  border-radius: 6px;
}
.legend {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 6px;
}
.ramp {
  flex: 0 1 160px;
  height: 8px;
  border-radius: 4px;
}
</style>
