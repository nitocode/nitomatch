<script setup lang="ts">
// The video of a match with, drawn over it, what the analysis saw: the players' boxes with their name in their
// team's colour, the ball and its trail. What is drawn is asked to the server by windows of 30 seconds and
// follows the picture shown (requestVideoFrameCallback where the browser has it). The page around it listens to
// `time` and `frame` (the players and the ball of the picture shown, for a live plan of the court) and can play
// one stretch of the video (`playSpan`). The default slot is laid over the picture (a drawing layer).
import { onMounted, onUnmounted, ref, watch } from 'vue'
import { api, type Point, type ShownFrame, type Team, type TeamSaid, type TrackedPlayer, type Tracks } from '../lib/api'
import { teamColour } from '../lib/format'

const props = withDefaults(
  defineProps<{
    match: string
    src: string
    size: [number, number] | null
    teams: Record<Team, TeamSaid>
    /** what to write on a player's box, by player id */
    names?: Record<string, string>
    boxes?: boolean
    labels?: boolean
    ball?: boolean
    /** false: nothing is asked nor drawn (a match not analysed yet) */
    tracked?: boolean
  }>(),
  { names: () => ({}), boxes: true, labels: true, ball: true, tracked: true },
)
const emit = defineEmits<{ time: [t: number]; frame: [frame: ShownFrame | null]; spanEnd: [] }>()

const video = ref<HTMLVideoElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
const natural = ref<[number, number] | null>(null)
const WINDOW_S = 30
const TRAIL_S = 0.6
/** a picture is drawn with the analysed frame nearest to it, this far at most (the analysis may skip frames) */
const NEAR_S = 0.09
const tracks = new Map<number, Tracks | 'loading'>()
/** how many times a window was refused: asked again a few times (the analysis may be running), then left */
const refused = new Map<number, number>()
const TRIES = 3
let stopAt: number | null = null
let mediaTime: number | null = null
let lastTime = -1
let lastKey = ''
let raf = 0

const sizeOf = (): [number, number] => props.size || natural.value || [1280, 720]

function windowAt(time: number): Tracks | null {
  if (!props.tracked) return null
  const key = Math.floor(time / WINDOW_S)
  const length = video.value?.duration || Infinity
  // the window shown, and the next one ahead of the video reaching it
  for (const k of [key, key + 1]) {
    if (tracks.has(k) || k < 0 || k * WINDOW_S >= length) continue
    tracks.set(k, 'loading')
    api
      .tracks(props.match, k * WINDOW_S, (k + 1) * WINDOW_S)
      .then((found) => {
        tracks.set(k, found)
        refused.delete(k)
        lastKey = ''
      })
      .catch(() => {
        const tries = (refused.get(k) || 0) + 1
        refused.set(k, tries)
        if (tries < TRIES) setTimeout(() => tracks.delete(k), 4000)
      })
  }
  const found = tracks.get(key)
  return found && found !== 'loading' ? found : null
}

/** two analysed frames further apart than this are not blended (a cut, a stretch not analysed) */
const BLEND_S = 0.2

/** what to draw at a time: the analysed frame at or before it, each player and the ball moved part of the way to
 * the next one (the video shows more pictures than were analysed: nothing steps from one to the next) */
function sampleAt(found: Tracks, time: number): { row: number; players: TrackedPlayer[]; ball: Point | null } | null {
  const row = rowAt(found, time)
  if (row < 0) return null
  const times = found.t
  let a = times[row] <= time ? row : row - 1
  if (a < 0) a = 0
  const b = a + 1
  const players = found.players[a] || []
  if (b >= times.length || times[b] - times[a] > BLEND_S || time <= times[a])
    return { row: a, players, ball: found.ball[a] }
  const share = Math.min(1, (time - times[a]) / (times[b] - times[a]))
  const next = new Map((found.players[b] || []).map((p) => [p.id, p]))
  const mix = (x: number, y: number) => x + (y - x) * share
  const moved = players.map((p) => {
    const q = next.get(p.id)
    if (!q) return p
    return {
      ...p,
      box: p.box.map((v, i) => mix(v, q.box[i])) as TrackedPlayer['box'],
      court: p.court && q.court ? ([mix(p.court[0], q.court[0]), mix(p.court[1], q.court[1])] as Point) : p.court,
    }
  })
  const [u, v] = [found.ball[a], found.ball[b]]
  const one = !found.ball_piece || found.ball_piece[a] === found.ball_piece[b]
  const ball = u && v && one ? ([mix(u[0], v[0]), mix(u[1], v[1])] as Point) : u
  return { row: a, players: moved, ball }
}

/** the analysed frame nearest to a time, -1 when none is near */
function rowAt(found: Tracks, time: number): number {
  const times = found.t
  if (!times.length) return -1
  let lo = 0
  let hi = times.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (times[mid] < time) lo = mid + 1
    else hi = mid
  }
  if (lo > 0 && Math.abs(times[lo - 1] - time) < Math.abs(times[lo] - time)) lo -= 1
  return Math.abs(times[lo] - time) <= NEAR_S ? lo : -1
}

function label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, colour: string, unit: number) {
  ctx.font = `700 ${Math.round(11 * unit)}px Bahnschrift, 'Segoe UI', system-ui, sans-serif`
  const w = ctx.measureText(text).width + 8 * unit
  const h = 15 * unit
  ctx.fillStyle = colour
  ctx.beginPath()
  ctx.roundRect(x - w / 2, y - h, w, h, 3 * unit)
  ctx.fill()
  ctx.fillStyle = '#04121c'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, x, y - h / 2 + unit)
}

function draw() {
  const el = canvas.value
  const player = video.value
  if (!el || !player) return
  const time = mediaTime ?? player.currentTime
  if (stopAt != null && player.currentTime >= stopAt) {
    player.pause()
    stopAt = null
    emit('spanEnd')
  }
  if (time !== lastTime) {
    lastTime = time
    emit('time', time)
  }
  const [w, h] = sizeOf()
  const found = windowAt(time)
  const sample = found ? sampleAt(found, time) : null
  const row = sample ? sample.row : -1
  const key = `${found ? found.start : 'x'}:${sample ? time.toFixed(3) : -1}:${props.boxes}:${props.labels}:${props.ball}:${w}`
  if (key === lastKey) return
  lastKey = key
  if (el.width !== w) el.width = w
  if (el.height !== h) el.height = h
  const ctx = el.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, w, h)
  if (!found || !sample) {
    emit('frame', null)
    return
  }
  const unit = w / 1100
  const players = sample.players
  if (props.boxes || props.labels) {
    for (const p of players) {
      const colour = teamColour(props.teams, p.team)
      // a player not seen on this frame (hidden a moment) is drawn a little lighter where they must be
      ctx.globalAlpha = p.est ? 0.6 : 1
      const [x1, y1, x2, y2] = p.box
      if (props.boxes) {
        // the corners of the box
        const c = Math.min(x2 - x1, y2 - y1) * 0.2
        ctx.strokeStyle = colour
        ctx.lineWidth = 2 * unit
        ctx.lineCap = 'round'
        ctx.beginPath()
        for (const [x, y, dx, dy] of [
          [x1, y1, 1, 1],
          [x2, y1, -1, 1],
          [x1, y2, 1, -1],
          [x2, y2, -1, -1],
        ]) {
          ctx.moveTo(x + dx * c, y)
          ctx.lineTo(x, y)
          ctx.lineTo(x, y + dy * c)
        }
        ctx.stroke()
      }
      if (props.labels) label(ctx, props.names[p.id] || p.id, (x1 + x2) / 2, y1 - 3 * unit, colour, unit)
    }
    ctx.globalAlpha = 1
  }
  const ball = sample.ball
  if (props.ball) {
    // the trail: where the ball was over the last moments, fading, on its piece of flight only (never a line
    // to where it was before it was lost); where it was not seen, placed along its flight, paler
    const from = found.t[row] - TRAIL_S
    const piece = found.ball_piece ? found.ball_piece[row] : 0
    const guessed = (k: number) => !!found.ball_est?.[k]
    let before: Point | null = null
    ctx.lineCap = 'round'
    for (let k = row; k >= 0 && found.t[k] >= from; k--) {
      if (found.ball_piece && found.ball_piece[k] !== piece) break
      const at = found.ball[k]
      if (at && before) {
        const age = (found.t[row] - found.t[k]) / TRAIL_S
        const pale = guessed(k) || guessed(k + 1)
        ctx.strokeStyle = pale ? `rgba(220, 225, 200, ${0.45 * (1 - age)})` : `rgba(255, 243, 107, ${0.75 * (1 - age)})`
        ctx.lineWidth = Math.max(1, 4 * unit * (1 - age))
        ctx.beginPath()
        ctx.moveTo(before[0], before[1])
        ctx.lineTo(at[0], at[1])
        ctx.stroke()
      }
      if (at) before = at
    }
    if (ball) {
      const pale = guessed(row)
      ctx.strokeStyle = pale ? 'rgba(220, 225, 200, 0.7)' : '#fff36b'
      ctx.lineWidth = (pale ? 1.4 : 2.2) * unit
      ctx.setLineDash(pale ? [4 * unit, 3 * unit] : [])
      ctx.beginPath()
      ctx.arc(ball[0], ball[1], 9 * unit, 0, 2 * Math.PI)
      ctx.stroke()
      ctx.setLineDash([])
    }
  }
  emit('frame', { t: found.t[row], players, ball: ball || null, ballCourt: found.ball_court[row] || null })
}

type FrameMeta = { mediaTime: number }
type FrameVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (callback: (now: number, meta: FrameMeta) => void) => number
}
function follow() {
  const player = video.value as FrameVideo | null
  if (!player?.requestVideoFrameCallback) return
  const onFrame = (_now: number, meta: FrameMeta) => {
    mediaTime = meta.mediaTime
    if (video.value) (video.value as FrameVideo).requestVideoFrameCallback?.(onFrame)
  }
  player.requestVideoFrameCallback(onFrame)
}
const loop = () => {
  draw()
  raf = requestAnimationFrame(loop)
}
onMounted(() => {
  follow()
  raf = requestAnimationFrame(loop)
})
onUnmounted(() => cancelAnimationFrame(raf))
watch(
  () => [props.match, props.tracked],
  () => {
    tracks.clear()
    refused.clear()
    lastKey = ''
  },
)
// drawn again with the names and the colours as they are now, even on a paused picture
watch(
  () => [props.names, props.teams],
  () => (lastKey = ''),
  { deep: true },
)

function seek(time: number) {
  if (!video.value) return
  stopAt = null
  mediaTime = null
  video.value.currentTime = Math.max(0, time)
}
/** plays the video from one time to another, then stops */
function playSpan(from: number, to: number) {
  if (!video.value) return
  mediaTime = null
  video.value.currentTime = Math.max(0, from)
  stopAt = to
  video.value.play().catch(() => {})
}
function step(seconds: number) {
  if (!video.value) return
  video.value.pause()
  seek(video.value.currentTime + seconds)
}
function clearTracks() {
  tracks.clear()
  refused.clear()
  lastKey = ''
}
/** the picture shown with what is drawn over it, as a PNG; `paint` adds a drawing (it gets the picture's size) */
function capture(paint?: (x: CanvasRenderingContext2D, w: number, h: number) => void): Promise<Blob | null> {
  const player = video.value
  if (!player || !player.videoWidth) return Promise.resolve(null)
  const out = document.createElement('canvas')
  out.width = player.videoWidth
  out.height = player.videoHeight
  const x = out.getContext('2d')
  if (!x) return Promise.resolve(null)
  x.drawImage(player, 0, 0, out.width, out.height)
  if (canvas.value?.width) x.drawImage(canvas.value, 0, 0, out.width, out.height)
  paint?.(x, out.width, out.height)
  return new Promise((ok) => out.toBlob(ok, 'image/png'))
}
defineExpose({ video, seek, playSpan, step, clearTracks, capture })
</script>

<template>
  <div class="tracked" :style="{ aspectRatio: `${sizeOf()[0]} / ${sizeOf()[1]}` }">
    <video
      ref="video"
      :src="src"
      controls
      playsinline
      preload="metadata"
      @loadedmetadata="natural = video ? [video.videoWidth, video.videoHeight] : null"
      @seeking="mediaTime = null"
    ></video>
    <canvas ref="canvas" aria-hidden="true"></canvas>
    <slot />
  </div>
</template>

<style scoped>
.tracked {
  position: relative;
  width: 100%;
  border-radius: var(--radius);
  overflow: hidden;
  background: #000;
}
video,
canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}
canvas {
  pointer-events: none;
}
</style>
