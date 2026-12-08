<script setup lang="ts">
// Passes on the pitch seen from above: an arrow from where the ball left to where it was received, in the team's
// colour when completed, grey and dashed when it went to the other team. Hover an arrow; click it: the video.
import { onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { MatchEvent } from '../lib/api'
import { clock } from '../lib/format'
import { topView, type TopView } from '../lib/pitch'
import { theme, type Theme } from '../lib/theme'

type Pass = MatchEvent & { x_m: number; y_m: number; x_to_m: number; y_to_m: number }

const props = withDefaults(
  defineProps<{
    /** match.json events of type pass */
    passes: MatchEvent[]
    pitch: { length_m: number; width_m: number; goal_width_m?: number } | null | undefined
    /** team id -> colour */
    colourOf: (team: string | null | undefined) => string
    /** player id -> short name */
    label: (id: string) => string
    width?: number
    look?: Theme
  }>(),
  { width: 640 },
)
const emit = defineEmits<{ seek: [t: number] }>()
const { t } = useI18n()
const canvas = ref<HTMLCanvasElement | null>(null)
defineExpose({ canvas })
let view: TopView | null = null

const usable = (): Pass[] =>
  props.passes.filter((p): p is Pass => [p.x_m, p.y_m, p.x_to_m, p.y_to_m].every((v) => v != null))

function arrow(ctx: CanvasRenderingContext2D, [ax, ay]: [number, number], [bx, by]: [number, number], head: number) {
  const angle = Math.atan2(by - ay, bx - ax)
  ctx.beginPath()
  ctx.moveTo(ax, ay)
  ctx.lineTo(bx, by)
  ctx.stroke()
  ctx.setLineDash([])
  ctx.beginPath()
  ctx.moveTo(bx, by)
  ctx.lineTo(bx - head * Math.cos(angle - 0.45), by - head * Math.sin(angle - 0.45))
  ctx.lineTo(bx - head * Math.cos(angle + 0.45), by - head * Math.sin(angle + 0.45))
  ctx.closePath()
  ctx.fill()
}

function draw() {
  if (!canvas.value || !props.pitch) return
  const v = topView({
    length: props.pitch.length_m,
    width: props.pitch.width_m,
    goal: props.pitch.goal_width_m,
    widthPx: props.width,
  })
  view = v
  const c = canvas.value
  c.width = v.width
  c.height = v.height
  const ctx = c.getContext('2d')!
  const look = props.look ?? theme.value
  v.drawPitch(ctx, { grass: look.page, lines: look.axis, camera: false })
  const lw = Math.max(1.5, props.width / 320)
  for (const done of [false, true]) {
    // the completed ones on top
    for (const p of usable().filter((q) => !!q.success === done)) {
      const colour = done ? props.colourOf(p.team) : look.muted
      ctx.strokeStyle = colour
      ctx.fillStyle = colour
      ctx.lineWidth = lw
      ctx.globalAlpha = done ? 0.9 : 0.75
      if (!done) ctx.setLineDash([5, 4])
      arrow(ctx, v.px(p.x_m, p.y_m), v.px(p.x_to_m, p.y_to_m), 4 + 2 * lw)
      const [x, y] = v.px(p.x_m, p.y_m)
      ctx.beginPath()
      ctx.arc(x, y, lw + 1, 0, 2 * Math.PI)
      ctx.fill()
    }
  }
  ctx.globalAlpha = 1
}
onMounted(draw)
watch(() => [props.passes, props.pitch, props.width, props.look, theme.value], draw, { deep: true })

const tip = ref<{ x: number; y: number; text: string } | null>(null)
let near: Pass | null = null
function nearest(e: MouseEvent): Pass | null {
  if (!view || !canvas.value) return null
  const box = canvas.value.getBoundingClientRect()
  const px = ((e.clientX - box.left) / box.width) * view.width
  const py = ((e.clientY - box.top) / box.height) * view.height
  let best: Pass | null = null
  let gap = 14
  for (const p of usable()) {
    // distance to the arrow
    const [ax, ay] = view.px(p.x_m, p.y_m)
    const [bx, by] = view.px(p.x_to_m, p.y_to_m)
    const len = Math.hypot(bx - ax, by - ay) || 1
    const f = Math.max(0, Math.min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (len * len)))
    const d = Math.hypot(px - ax - f * (bx - ax), py - ay - f * (by - ay))
    if (d < gap) {
      best = p
      gap = d
    }
  }
  return best
}
function move(e: MouseEvent) {
  near = nearest(e)
  if (!near) {
    tip.value = null
    return
  }
  const from = near.player ? props.label(near.player) : t('football.actionText.unknown')
  const how = near.success && near.to ? `→ ${props.label(near.to)}` : t('football.passmap.missedShort')
  tip.value = {
    x: e.clientX + 12,
    y: e.clientY + 12,
    text: `${clock(near.t)} · ${from} ${how}\n${t('football.clickForVideo')}`,
  }
}
</script>

<template>
  <div class="map">
    <canvas
      ref="canvas"
      role="img"
      :aria-label="t('football.passmap.title')"
      :class="{ point: tip }"
      @mousemove="move"
      @mouseleave="tip = null"
      @click="near && emit('seek', near.t)"
    ></canvas>
    <div class="legend">
      <span><i class="line"></i> {{ t('football.passmap.completed') }}</span>
      <span><i class="line dashed"></i> {{ t('football.passmap.missed') }}</span>
    </div>
    <div v-if="tip" class="tooltip" :style="{ left: tip.x + 'px', top: tip.y + 'px', whiteSpace: 'pre-line' }">
      {{ tip.text }}
    </div>
  </div>
</template>

<style scoped>
canvas {
  width: 100%;
  height: auto;
  display: block;
  border-radius: 6px;
}
canvas.point {
  cursor: pointer;
}
.legend {
  display: flex;
  gap: 14px;
  font-size: 12px;
  color: var(--muted);
  margin-top: 6px;
  flex-wrap: wrap;
}
.line {
  display: inline-block;
  width: 22px;
  border-top: 2px solid var(--muted);
  vertical-align: middle;
}
.line.dashed {
  border-top-style: dashed;
}
</style>
