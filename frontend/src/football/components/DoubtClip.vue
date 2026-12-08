<script setup lang="ts">
// The moment of doubt of a question: the camera's video a few seconds around it, played in a loop, the player
// asked about framed as he moves (his box from the tracking), slow motion and a zoom on him.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'

/** a box at a time: [t, x1, y1, x2, y2] (seconds of the camera's video, pixels) */
type BoxRow = [number, number, number, number, number]
export interface Doubt {
  video_url: string
  /** the stretch of video to loop: [from, to] in seconds */
  clip: [number, number]
  boxes: BoxRow[]
  size: [number, number] | null
  /** the moment of doubt, seconds of the camera's video */
  time: number
}

const props = defineProps<{ question: Doubt }>()
const { t } = useI18n()
const video = ref<HTMLVideoElement | null>(null)
const now = ref(props.question.time)
const playing = ref(true)
const slow = ref(false)
const zoomed = ref(true)
const ready = ref(false)
let frame = 0

const W = computed(() => props.question.size?.[0] || 1280)
const H = computed(() => props.question.size?.[1] || 720)
const boxes = computed(() => props.question.boxes || [])
// the box at the time shown: between the two rows around it
const box = computed<number[] | null>(() => {
  const rows = boxes.value
  if (!rows.length) return null
  const k = rows.findIndex((r) => r[0] >= now.value)
  if (k <= 0) return Math.abs(rows[0][0] - now.value) < 0.6 ? rows[0].slice(1) : null
  const a = rows[k - 1]
  const b = rows[k]
  if (b[0] - a[0] > 1.2) return now.value - a[0] < 0.3 ? a.slice(1) : null // unseen meanwhile
  const w = (now.value - a[0]) / Math.max(b[0] - a[0], 1e-6)
  return a.slice(1).map((v, i) => v + w * (b[i + 1] - v))
})
// the zoom follows the player at the moment of doubt
const centre = computed(() => {
  const first: BoxRow = boxes.value[0] || [0, W.value / 2, H.value / 2, W.value / 2, H.value / 2]
  const mid = boxes.value.reduce(
    (best, r) => (Math.abs(r[0] - props.question.time) < Math.abs(best[0] - props.question.time) ? r : best),
    first,
  )
  return [((mid[1] + mid[3]) / 2 / W.value) * 100, ((mid[2] + mid[4]) / 2 / H.value) * 100]
})
const scale = computed(() => {
  if (!zoomed.value || !boxes.value.length) return 1
  const tall = Math.max(...boxes.value.map((r) => r[4] - r[2]))
  return Math.min(3.5, Math.max(1, (0.45 * H.value) / Math.max(tall, 1)))
})

function start() {
  const v = video.value
  if (!v) return
  v.currentTime = props.question.clip[0]
  v.playbackRate = slow.value ? 0.5 : 1
  ready.value = true
  if (playing.value) {
    v.play().catch(() => {
      playing.value = false
    })
  }
}
// the loop around the moment: on each drawn frame (smooth box), and on the video's own time updates (a hidden
// tab draws no frames)
function keep() {
  const v = video.value
  if (!v || !ready.value) return
  now.value = v.currentTime
  if (v.currentTime >= props.question.clip[1] || v.currentTime < props.question.clip[0] - 1)
    v.currentTime = props.question.clip[0]
}
function tick() {
  keep()
  frame = requestAnimationFrame(tick)
}
onMounted(() => {
  frame = requestAnimationFrame(tick)
})
onUnmounted(() => cancelAnimationFrame(frame))

function toggle() {
  const v = video.value
  if (!v) return
  playing.value = v.paused
  if (v.paused) v.play().catch(() => {})
  else v.pause()
}
function again() {
  if (!video.value) return
  video.value.currentTime = props.question.clip[0]
  if (!playing.value) toggle()
}
function slower() {
  slow.value = !slow.value
  if (video.value) video.value.playbackRate = slow.value ? 0.5 : 1
}
const moment = computed(() => Math.abs(now.value - props.question.time) < 0.6)
</script>

<template>
  <figure class="clip">
    <div class="frame" :style="{ aspectRatio: `${W} / ${H}` }">
      <div class="zoom" :style="{ transform: `scale(${scale})`, transformOrigin: `${centre[0]}% ${centre[1]}%` }">
        <video
          ref="video"
          :src="`${question.video_url}#t=${question.clip[0]}`"
          muted
          playsinline
          preload="auto"
          @loadedmetadata="start"
          @timeupdate="keep"
        ></video>
        <svg :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" aria-hidden="true">
          <rect
            v-if="box"
            :x="box[0] - 4"
            :y="box[1] - 4"
            :width="box[2] - box[0] + 8"
            :height="box[3] - box[1] + 8"
            rx="6"
            fill="none"
            :stroke="moment ? '#ffb547' : '#4fd8ff'"
            :stroke-width="3 / scale"
          />
        </svg>
      </div>
      <span v-if="!ready" class="loading">{{ t('football.doubt.loading') }}</span>
    </div>
    <figcaption class="row controls">
      <button class="btn sm" type="button" @click="toggle">
        {{ playing ? `❚❚ ${t('football.pause')}` : `▶ ${t('football.play')}` }}
      </button>
      <button class="btn sm" type="button" @click="again">↺ {{ t('football.doubt.again') }}</button>
      <button class="btn sm" type="button" :class="{ primary: slow }" @click="slower">
        {{ t('football.doubt.slow') }}
      </button>
      <button
        class="btn sm"
        type="button"
        :class="{ primary: zoomed }"
        :disabled="!boxes.length"
        @click="zoomed = !zoomed"
      >
        {{ t('football.doubt.zoom') }}
      </button>
      <small class="muted">{{ t('football.doubt.framed') }}{{ moment ? t('football.doubt.moment') : '' }}</small>
    </figcaption>
  </figure>
</template>

<style scoped>
/* its content is all positioned: the frame takes the whole width, its height from the video's shape */
.clip {
  margin: 0;
  display: grid;
  gap: 8px;
  justify-items: stretch;
  width: 100%;
}
.frame {
  position: relative;
  width: 100%;
  overflow: hidden;
  border-radius: var(--radius);
  background: #000;
}
.zoom {
  position: absolute;
  inset: 0;
  transition: transform 0.4s ease;
}
video,
svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
video {
  object-fit: fill;
}
.loading {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  color: #ffffff;
  font-size: 14px;
}
.controls {
  gap: 6px;
}
</style>
