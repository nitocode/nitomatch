<script setup lang="ts">
// Naming on the video, at any moment: pause, tap a player, say who it is. Each answer is a landmark for the next
// calculation (in names.yaml: this piece of track is this player, or someone of this team, or not a player): the
// player is kept with that name, in that team, and nobody else gets it. The more players shown, at a few different
// moments, the better the identities. Nothing is recomputed until the owner asks.
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, followJob, isRunning, type Job, type MatchInfo } from '../lib/api'
import { clock } from '../lib/format'
import { theme } from '../lib/theme'

/** a box of the video: [time, track, x1, y1, x2, y2, index of the player found, piece of the track] */
type BoxRow = [number, number, number, number, number, number, number, number]
interface Chunk {
  times: number[]
  byTime: Map<number, BoxRow[]>
  size: [number, number]
}
interface Tag {
  track: number
  piece: number | null
  who: string
  refused: boolean
}
interface Found {
  id: string
  name: string | null
  /** the shirt number read on the video, when one was */
  number?: number | null
  team: string | null
}
interface Selection {
  track: number
  piece: number
  t: number
  box: number[]
  guess: string | null
  guessTeam: string | null
  said: string | null
}

/** arg: a camera, camera@second, or camera@second@track */
const props = defineProps<{ match: string; arg?: string }>()
const { t } = useI18n()
/** seconds of boxes asked at once */
const CHUNK = 10
const info = ref<MatchInfo | null>(null)
const camera = ref('')
const video = ref<HTMLVideoElement | null>(null)
const now = ref(0)
const length = ref(0)
const playing = ref(false)
const slow = ref(false)
const zoomed = ref(false)
/** chunk number -> its boxes (null while loading) */
const chunks = reactive<Record<number, Chunk | null>>({})
/** who the analysis found (a box points at one by its index) */
const players = ref<Found[]>([])
/** what the owner said on this camera (names.yaml) */
const tags = ref<Tag[]>([])
/** the box tapped */
const selected = ref<Selection | null>(null)
/** a first name not in the composition */
const other = ref('')
const error = ref('')
/** things said since the results were computed */
const pending = ref(false)
/** things said on this page */
const said = ref(0)
const job = ref<Job | null>(null)
const busy = ref(false)
let frame = 0
let stop: (() => void) | null = null

const [argCamera, argTime, argTrack] = (props.arg || '').split('@')
/** from a picture of the Players screen: that box, selected */
let wanted: number | null = argTrack ? Number(argTrack) : null
const cameras = computed(() => (info.value?.cameras || []).filter((c) => c.detected))
const current = computed(() => cameras.value.find((c) => c.id === camera.value))
const teams = computed(() => info.value?.teams || [])
const roster = computed(() => info.value?.roster || [])
const running = computed(() => isRunning(job.value))
const colourOf = (team: string | null | undefined) =>
  theme.value.series[teams.value.findIndex((x) => x.id === team)] || '#8ea3b7'
const teamName = (id: string) => teams.value.find((x) => x.id === id)?.name || id

async function load() {
  info.value = await api.match(props.match)
  camera.value = cameras.value.find((c) => c.id === argCamera)?.id || cameras.value[0]?.id || ''
  api
    .results(props.match)
    .then((r) => {
      pending.value = r.pending
    })
    .catch(() => {})
}
onMounted(() => {
  load().catch((e) => {
    error.value = (e as Error).message
  })
  frame = requestAnimationFrame(tick)
  window.addEventListener('keydown', key)
})
onUnmounted(() => {
  cancelAnimationFrame(frame)
  stop?.()
  window.removeEventListener('keydown', key)
})
const forget = () => {
  for (const k of Object.keys(chunks)) delete chunks[Number(k)]
}
watch(camera, () => {
  forget()
  selected.value = null
})

// the boxes, 10 s at a time, asked a little ahead of the video
async function fetchChunk(k: number) {
  if (k < 0 || k in chunks || !camera.value) return
  chunks[k] = null
  try {
    const found = await api.people(props.match, camera.value, k * CHUNK, (k + 1) * CHUNK)
    const byTime = new Map<number, BoxRow[]>()
    for (const r of found.rows as BoxRow[]) {
      if (!byTime.has(r[0])) byTime.set(r[0], [])
      byTime.get(r[0])!.push(r)
    }
    players.value = found.players
    tags.value = found.tags
    chunks[k] = { times: [...byTime.keys()].sort((a, b) => a - b), byTime, size: found.size }
  } catch (e) {
    delete chunks[k]
    error.value = (e as Error).message
  }
}
function ensure(s: number) {
  const k = Math.floor(s / CHUNK)
  fetchChunk(k)
  if (s - k * CHUNK > CHUNK * 0.6) fetchChunk(k + 1)
}
function reloadBoxes() {
  forget()
  ensure(now.value)
}

function tick() {
  const v = video.value
  if (v && v.readyState >= 1) {
    now.value = v.currentTime
    ensure(now.value)
  }
  frame = requestAnimationFrame(tick)
}
function ready() {
  const v = video.value
  if (!v) return
  length.value = v.duration || 0
  const start = Number(argTime)
  if (start > 0) v.currentTime = Math.min(start, length.value - 0.5)
  ensure(v.currentTime)
}

// the boxes of the frame shown: the nearest time of the chunk, closest players drawn last (tapped first)
const size = computed<[number, number]>(() => Object.values(chunks).find((c) => c?.size)?.size || [1280, 720])
const frameEl = ref<HTMLElement | null>(null)
const shownWidth = ref(640)
/** picture pixels per screen pixel */
const unit = computed(() => size.value[0] / Math.max(shownWidth.value, 1))
const zoom = computed(() => (zoomed.value ? 2.2 : 1))
let watcher: ResizeObserver | null = null
watch(frameEl, (el) => {
  watcher?.disconnect()
  if (!el) return
  watcher = new ResizeObserver(([e]) => {
    shownWidth.value = e.contentRect.width
  })
  watcher.observe(el)
})
onUnmounted(() => watcher?.disconnect())
const boxes = computed<BoxRow[]>(() => {
  const c = chunks[Math.floor(now.value / CHUNK)]
  if (!c || !c.times.length) return []
  let lo = 0
  let hi = c.times.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (c.times[mid] < now.value) lo = mid + 1
    else hi = mid
  }
  if (lo > 0 && Math.abs(c.times[lo - 1] - now.value) < Math.abs(c.times[lo] - now.value)) lo--
  if (Math.abs(c.times[lo] - now.value) > 0.3) return []
  return [...(c.byTime.get(c.times[lo]) || [])].sort((a, b) => a[5] - b[5])
})
watch(boxes, (list) => {
  if (wanted == null || Math.abs(now.value - Number(argTime)) > 0.5) return
  const r = list.find((x) => x[1] === wanted)
  if (r) {
    wanted = null
    choose(r)
  }
})
// what the owner said of a piece of track (the latest line wins), and who that is
const saidOf = computed(
  () => new Map(tags.value.filter((x) => !x.refused && x.piece != null).map((x) => [`${x.track}:${x.piece}`, x])),
)
const tagOf = (r: BoxRow) => saidOf.value.get(`${r[1]}:${r[7]}`)
const whoLabel = (who: string) =>
  who === '@none' ? t('football.tag.notAPlayer') : who.startsWith('@') ? `${teamName(who.slice(1))} ?` : who
const teamOfWho = (who: string) =>
  who.startsWith('@') ? (who === '@none' ? null : who.slice(1)) : roster.value.find((p) => p.name === who)?.team
function look(r: BoxRow) {
  const tag = tagOf(r)
  if (tag) return { label: whoLabel(tag.who), team: teamOfWho(tag.who), sure: true, none: tag.who === '@none' }
  const p = players.value[r[6]]
  return { label: p ? p.name || (p.number != null ? `#${p.number}` : p.id) : '?', team: p?.team, sure: false, none: !p }
}
const isSelected = (r: BoxRow) => !!selected.value && selected.value.track === r[1] && selected.value.piece === r[7]

function choose(r: BoxRow) {
  video.value?.pause()
  playing.value = false
  const p = players.value[r[6]]
  selected.value = {
    track: r[1],
    piece: r[7],
    t: r[0],
    box: r.slice(2, 6),
    guess: p?.name || null,
    guessTeam: p?.team || null,
    said: tagOf(r)?.who || null,
  }
  other.value = ''
}
async function pick(who: string) {
  const s = selected.value
  if (!s) return
  busy.value = true
  error.value = ''
  try {
    const res = await api.tag(props.match, camera.value, s.track, s.t, who)
    tags.value = res.tags as Tag[]
    pending.value = res.pending
    said.value++
    selected.value = null
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}

// how many times each player was shown on this camera: who is still to show
const shown = computed(() => {
  const count: Record<string, number> = {}
  for (const x of tags.value) if (!x.refused) count[x.who] = (count[x.who] || 0) + 1
  return count
})
const byTeam = computed(() => teams.value.map((x) => ({ ...x, players: roster.value.filter((p) => p.team === x.id) })))
const missing = computed(() => roster.value.filter((p) => !shown.value[p.name]))

// the video
function toggle() {
  const v = video.value
  if (!v) return
  wanted = null
  if (v.paused) {
    selected.value = null
    v.play().catch(() => {})
  } else v.pause()
  playing.value = !v.paused
}
function jump(by: number) {
  const v = video.value
  if (!v) return
  v.currentTime = Math.max(0, Math.min(length.value, v.currentTime + by))
  if (Math.abs(by) < 1) {
    v.pause()
    playing.value = false
  }
}
function seek(e: Event) {
  if (video.value) video.value.currentTime = Number((e.target as HTMLInputElement).value)
}
function slower() {
  slow.value = !slow.value
  if (video.value) video.value.playbackRate = slow.value ? 0.5 : 1
}
function key(e: KeyboardEvent) {
  if (['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes((e.target as HTMLElement).tagName)) return
  if (e.key === ' ') {
    e.preventDefault()
    toggle()
  } else if (e.key === 'ArrowLeft') jump(e.shiftKey ? -5 : -0.2)
  else if (e.key === 'ArrowRight') jump(e.shiftKey ? 5 : 0.2)
  else if (e.key === 'Escape') selected.value = null
}
const origin = computed(() => {
  const b = selected.value?.box
  if (!b) return '50% 50%'
  return `${((b[0] + b[2]) / 2 / size.value[0]) * 100}% ${((b[1] + b[3]) / 2 / size.value[1]) * 100}%`
})

async function recompute() {
  error.value = ''
  try {
    const j = await api.recompute(props.match)
    job.value = j
    stop = followJob(j.id, (state) => {
      job.value = state
      if (state.state === 'done') {
        pending.value = false
        said.value = 0
        reloadBoxes()
      }
    })
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function cancel() {
  if (!job.value) return
  try {
    job.value = await api.cancel(job.value.id)
  } catch (e) {
    error.value = (e as Error).message
  }
}
const stepsDone = computed(() => (job.value ? job.value.steps.filter((s) => s.state === 'done').length : 0))
const tab = (name: string) => ({ name: 'football-match', params: { id: props.match, tab: name } })
</script>

<template>
  <div class="fb">
    <div class="spread">
      <div class="stack">
        <h2>{{ t('football.analysis.tagOnVideo') }}</h2>
        <small>{{ t('football.tag.help') }}</small>
      </div>
      <div class="row">
        <RouterLink class="btn sm" :to="tab('players')">{{ t('football.tag.thumbnails') }}</RouterLink>
        <select v-if="cameras.length > 1" v-model="camera" class="cam" :aria-label="t('football.analysis.col.camera')">
          <option v-for="c in cameras" :key="c.id" :value="c.id">{{ c.id }}</option>
        </select>
      </div>
    </div>

    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="info && !cameras.length" class="notice">
      {{ t('football.players.none') }} <RouterLink :to="tab('analysis')">{{ t('football.tabs.analysis') }}</RouterLink>
    </p>

    <section v-if="current" class="layout">
      <div class="stage">
        <div ref="frameEl" class="frame" :style="{ aspectRatio: `${size[0]} / ${size[1]}` }">
          <div class="zoom" :style="{ transform: `scale(${zoom})`, transformOrigin: origin }">
            <video
              ref="video"
              :src="current.video_url"
              muted
              playsinline
              preload="auto"
              @loadedmetadata="ready"
              @play="playing = true"
              @pause="playing = false"
            ></video>
            <svg :viewBox="`0 0 ${size[0]} ${size[1]}`" preserveAspectRatio="none" @click.self="toggle">
              <g
                v-for="r in boxes"
                :key="`${r[1]}:${r[7]}`"
                class="box"
                :class="{ on: isSelected(r) }"
                @click.stop="choose(r)"
              >
                <rect
                  :x="r[2] - 8 * unit"
                  :y="r[3] - 8 * unit"
                  :width="r[4] - r[2] + 16 * unit"
                  :height="r[5] - r[3] + 16 * unit"
                  class="hit"
                />
                <rect
                  :x="r[2]"
                  :y="r[3]"
                  :width="r[4] - r[2]"
                  :height="r[5] - r[3]"
                  rx="4"
                  fill="none"
                  :stroke="isSelected(r) ? '#ffb547' : look(r).none ? '#bdbdbd' : colourOf(look(r).team)"
                  vector-effect="non-scaling-stroke"
                  :stroke-width="isSelected(r) ? 3 : look(r).sure ? 2.5 : 1.5"
                  :stroke-dasharray="look(r).sure ? '' : '5 3'"
                />
                <text
                  :x="r[2]"
                  :y="r[3] - (4 * unit) / zoom"
                  :font-size="(12 * unit) / zoom"
                  :stroke-width="(3 * unit) / zoom"
                  class="name"
                >
                  {{ look(r).sure ? '✓ ' : '' }}{{ look(r).label }}
                </text>
              </g>
            </svg>
          </div>
          <span v-if="!length" class="loading">{{ t('football.doubt.loading') }}</span>
        </div>
        <div class="row controls">
          <button class="btn sm play" @click="toggle">
            {{ playing ? `❚❚ ${t('football.pause')}` : `▶ ${t('football.play')}` }}
          </button>
          <button class="btn sm" :aria-label="t('football.tag.back5')" @click="jump(-5)">−5 s</button>
          <button class="btn sm" :aria-label="t('football.tag.previousFrame')" @click="jump(-0.2)">◀</button>
          <button class="btn sm" :aria-label="t('football.tag.nextFrame')" @click="jump(0.2)">▶</button>
          <button class="btn sm" :aria-label="t('football.tag.forward5')" @click="jump(5)">+5 s</button>
          <button class="btn sm" :class="{ primary: slow }" @click="slower">{{ t('football.doubt.slow') }}</button>
          <button class="btn sm" :class="{ primary: zoomed }" @click="zoomed = !zoomed">
            {{ t('football.doubt.zoom') }}
          </button>
          <small class="time">{{ clock(now) }} / {{ clock(length) }}</small>
        </div>
        <input
          class="seek"
          type="range"
          min="0"
          :max="length || 1"
          step="0.1"
          :value="now"
          :aria-label="t('football.tag.moment')"
          @input="seek"
        />
        <small class="muted">{{ t('football.tag.legend') }}</small>
      </div>

      <aside class="side">
        <div v-if="selected" class="panel hud picker">
          <header>
            <div class="stack tight">
              <h3>{{ t('football.tag.who') }}</h3>
              <small>
                {{ t('football.tag.thinks', { time: clock(selected.t) }) }}
                <b>{{ selected.guess || t('football.tag.nobodyNamed') }}</b><template v-if="selected.guessTeam">
                  ({{ teamName(selected.guessTeam) }})</template
                >.
                <template v-if="selected.said">
                  {{ t('football.tag.youSaid') }} <b>{{ whoLabel(selected.said) }}</b>.</template
                >
              </small>
            </div>
            <button class="btn ghost sm" :aria-label="t('football.close')" @click="selected = null">✕</button>
          </header>
          <div v-for="x in byTeam" :key="x.id" class="stack tight">
            <small class="label"><span class="dot" :style="{ background: colourOf(x.id) }"></span> {{ x.name }}</small>
            <div class="row names">
              <button
                v-for="p in x.players"
                :key="p.name"
                class="btn sm"
                :disabled="busy"
                :class="{ primary: selected.said === p.name, guess: !selected.said && selected.guess === p.name }"
                @click="pick(p.name)"
              >
                {{ p.name }}<span v-if="shown[p.name]" class="count">{{ shown[p.name] }}</span>
              </button>
              <button
                class="btn sm ghost"
                :disabled="busy"
                :class="{ primary: selected.said === `@${x.id}` }"
                @click="pick(`@${x.id}`)"
              >
                {{ t('football.tag.someoneOf', { team: x.name }) }}
              </button>
            </div>
          </div>
          <div class="row">
            <input
              v-model="other"
              type="text"
              class="grow"
              :placeholder="t('football.tag.otherName')"
              @keyup.enter="other.trim() && pick(other.trim())"
            />
            <button class="btn sm" :disabled="busy || !other.trim()" @click="pick(other.trim())">OK</button>
          </div>
          <div class="row">
            <button
              class="btn sm"
              :disabled="busy"
              :class="{ primary: selected.said === '@none' }"
              @click="pick('@none')"
            >
              {{ t('football.tag.notAPlayer') }}
            </button>
            <button v-if="selected.said" class="btn sm danger" :disabled="busy" @click="pick('')">
              {{ t('football.tag.eraseMine') }}
            </button>
          </div>
          <small v-if="!roster.length" class="muted">{{ t('football.tag.addNames') }}</small>
        </div>

        <div class="panel">
          <h3>{{ t('football.tag.shown') }}</h3>
          <small>{{ t('football.tag.shownHelp') }}</small>
          <div v-for="x in byTeam" :key="x.id" class="row">
            <span class="dot" :style="{ background: colourOf(x.id) }"></span>
            <span v-for="p in x.players" :key="p.name" class="badge who" :class="shown[p.name] ? 'done' : ''">
              {{ p.name }}<template v-if="shown[p.name]"> ×{{ shown[p.name] }}</template>
            </span>
          </div>
          <small v-if="roster.length && !missing.length" class="muted">{{ t('football.tag.allShown') }}</small>
        </div>
      </aside>
    </section>

    <div v-if="said || pending || running || job" class="savebar">
      <span v-if="running && job"
        >{{ t('football.players.recomputingShort') }} ({{ stepsDone }}/{{ job.steps.length }})</span
      >
      <span v-else-if="job?.state === 'done' && !pending">{{ t('football.tag.recomputed') }}</span>
      <span v-else-if="job?.state === 'failed'">{{ t('football.failed', { msg: job.error }) }}</span>
      <span v-else>{{ said ? t('football.tag.saidHere', said) : t('football.players.waiting') }}</span>
      <button v-if="running" class="btn danger go" @click="cancel">■ {{ t('football.analysis.stop') }}</button>
      <button v-else class="btn primary go" :disabled="!pending" @click="recompute">
        {{ t('football.players.recompute') }}
      </button>
    </div>
  </div>
</template>

<style scoped>
.tight {
  gap: 4px;
}
.cam {
  width: auto;
}
.layout {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 2.2fr) minmax(280px, 1fr);
  align-items: start;
}
.stage {
  display: grid;
  gap: 8px;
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
  transition: transform 0.3s ease;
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
svg {
  cursor: pointer;
}
.box {
  cursor: pointer;
}
.box .hit {
  fill: transparent;
}
.box:hover rect:not(.hit) {
  stroke-width: 3;
}
.name {
  fill: #ffffff;
  font-weight: 700;
  paint-order: stroke;
  stroke: rgba(0, 0, 0, 0.75);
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
/* the same width whether it says "play" or "pause" */
.play {
  min-width: 96px;
}
.time {
  margin-left: auto;
  font-variant-numeric: tabular-nums;
}
.side {
  display: grid;
  gap: 16px;
  position: sticky;
  top: 70px;
}
small.label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
}
.names {
  gap: 6px;
}
.names .btn.guess {
  border-color: var(--accent);
}
.count {
  margin-left: 4px;
  font-size: 11px;
  opacity: 0.7;
}
.who {
  text-transform: none;
  letter-spacing: 0;
}
.grow {
  flex: 1;
}
.savebar {
  position: sticky;
  bottom: 12px;
  z-index: 15;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 10px 12px 10px 16px;
  border-radius: var(--radius);
  background: #04121c;
  border: 1px solid var(--accent);
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
}
.go {
  min-width: 150px;
}
@media (max-width: 900px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .side {
    position: static;
  }
}
</style>
