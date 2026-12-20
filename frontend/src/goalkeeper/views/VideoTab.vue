<script setup lang="ts">
// The video of a session with its actions beside it: the goalkeeper and the ball are drawn as the analysis saw
// them, each action is played from just before the shot, and the owner says in one click what the analysis could
// not see (save or goal), corrects what it got wrong, adds what it missed. Each change is saved at once and the
// results follow.
import { computed, defineAsyncComponent, inject, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import ReviewLayout from '../../components/match/ReviewLayout.vue'
import ReviewRow from '../../components/match/ReviewRow.vue'
import AngleDiagram from '../components/AngleDiagram.vue'
const Replay3D = defineAsyncComponent(() => import('../components/Replay3D.vue'))
import { api, type Action, type Correction, type Document, type Pin, type SessionInfo, type Tracks } from '../lib/api'
import { clock, metres, said, seconds, title, tone } from '../lib/format'

const props = defineProps<{ session: string; info: SessionInfo }>()
const { t } = useI18n()
const router = useRouter()
const reload = inject<() => Promise<void>>('reload', async () => {})

const doc = ref<Document | null>(null)
const error = ref('')
const saving = ref(false)
const corrections = ref<Correction[]>([...props.info.corrections])
const pins = ref<Pin[]>([...props.info.pins])
const fps = computed(() => props.info.fps || 25)
const size = computed<[number, number]>(() => props.info.size || [1280, 720])

onMounted(async () => {
  try {
    doc.value = await api.results(props.session)
  } catch (e) {
    error.value = (e as Error).message
  }
})

// ---- the list ---------------------------------------------------------------------------------------------
type Filter = 'all' | 'ask' | 'save' | 'goal'
const filter = ref<Filter>('all')
const actions = computed(() => doc.value?.events || [])
const counted = (a: Action) => !a.ignored && !a.replay_of
const toConfirm = computed(() => actions.value.filter((a) => counted(a) && a.outcome === 'unknown'))
const shown = computed(() =>
  actions.value.filter((a) =>
    filter.value === 'all'
      ? true
      : filter.value === 'ask'
        ? counted(a) && a.outcome === 'unknown'
        : counted(a) && a.outcome === filter.value,
  ),
)
const count = (kind: Filter) =>
  kind === 'all'
    ? actions.value.length
    : kind === 'ask'
      ? toConfirm.value.length
      : actions.value.filter((a) => counted(a) && a.outcome === kind).length
const COLOUR: Record<string, string> = {
  good: 'var(--accent-2)',
  bad: 'var(--danger)',
  ask: 'var(--orange)',
  plain: 'var(--dim)',
}

// ---- the video --------------------------------------------------------------------------------------------
const video = ref<HTMLVideoElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
const now = ref(0)
const speed = ref(1)
const BEFORE_S = 1.5 // an action is played from this long before it...
const AFTER_S = 2.0 // ...to this long after
const selectedT = ref<number | null>(null)
const selected = computed<Action | null>(() => {
  if (selectedT.value == null) return null
  let best: Action | null = null
  for (const a of actions.value)
    if (
      Math.abs(a.t - selectedT.value) <= 0.8 &&
      (!best || Math.abs(a.t - selectedT.value) < Math.abs(best.t - selectedT.value))
    )
      best = a
  return best
})
const playing = computed(() => {
  // the action the video is on
  for (const a of actions.value) if (now.value >= a.t - BEFORE_S && now.value <= a.end_s + AFTER_S) return a.id
  return null
})
let stopAt: number | null = null
function go(action: Action, play = true) {
  selectedT.value = action.t
  mode.value = null
  if (!video.value) return
  video.value.currentTime = Math.max(0, (action.shot?.t ?? action.t) - BEFORE_S)
  stopAt = action.end_s + AFTER_S
  if (play) video.value.play().catch(() => {})
}
const replay = () => selected.value && go(selected.value)
function step(by: number) {
  if (!video.value) return
  video.value.pause()
  video.value.currentTime = Math.max(0, video.value.currentTime + by / fps.value)
}
function neighbour(by: number) {
  const list = shown.value
  if (!list.length) return
  const at = selected.value ? list.findIndex((a) => a.id === selected.value?.id) : -1
  const next = list[Math.min(list.length - 1, Math.max(0, at + by))]
  if (next) go(next)
}
watch(speed, (v) => video.value && (video.value.playbackRate = v))

// ---- what is drawn over the video -------------------------------------------------------------------------
const WINDOW_S = 20
const tracks = new Map<number, Tracks | 'loading'>()
function wanted(time: number) {
  const key = Math.floor(time / WINDOW_S)
  for (const k of [key, key + 1]) {
    if (tracks.has(k) || k < 0) continue
    tracks.set(k, 'loading')
    api
      .tracks(props.session, k * WINDOW_S, (k + 1) * WINDOW_S)
      .then((found) => tracks.set(k, found))
      .catch(() => tracks.delete(k))
  }
  const found = tracks.get(key)
  return found && found !== 'loading' ? found : null
}
// the goalkeeper's skeleton (blue standing, orange on the ground) and the corners of their box, and the yellow
// circle of the ball: each shown or not, as the owner last chose on this browser (the clicks are always drawn)
const SKELETON_KEY = 'nitomatch.goalkeeper.skeleton'
const skeleton = ref(localStorage.getItem(SKELETON_KEY) !== '0')
watch(skeleton, (on) => localStorage.setItem(SKELETON_KEY, on ? '1' : '0'))
const BALL_KEY = 'nitomatch.goalkeeper.ball'
const ballShown = ref(localStorage.getItem(BALL_KEY) !== '0')
watch(ballShown, (on) => localStorage.setItem(BALL_KEY, on ? '1' : '0'))
const BONES: [number, number][] = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
] // prettier-ignore
function draw() {
  const el = canvas.value
  const player = video.value
  if (!el || !player) return
  const [w, h] = size.value
  if (el.width !== w) el.width = w
  if (el.height !== h) el.height = h
  const ctx = el.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, w, h)
  now.value = player.currentTime
  if (stopAt != null && player.currentTime >= stopAt) {
    player.pause()
    stopAt = null
  }
  const found = wanted(player.currentTime)
  const frame = Math.round(player.currentTime * fps.value)
  const unit = w / 640
  if (found && found.frames.length) {
    // the row of this frame: the nearest one analysed, two frames away at most
    let lo = 0
    let hi = found.frames.length - 1
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (found.frames[mid] < frame) lo = mid + 1
      else hi = mid
    }
    if (lo > 0 && Math.abs(found.frames[lo - 1] - frame) < Math.abs(found.frames[lo] - frame)) lo -= 1
    if (Math.abs(found.frames[lo] - frame) <= 2 && skeleton.value) {
      const colour = found.down[lo] ? '#ffb547' : '#4fd8ff'
      const points = found.points[lo]
      ctx.lineWidth = 2 * unit
      ctx.strokeStyle = colour
      ctx.lineCap = 'round'
      for (const [a, b] of BONES) {
        const p = points[a]
        const q = points[b]
        if (!p || !q) continue
        ctx.beginPath()
        ctx.moveTo(p[0], p[1])
        ctx.lineTo(q[0], q[1])
        ctx.stroke()
      }
      ctx.fillStyle = colour
      for (let k = 5; k < 17; k++) {
        const p = points[k]
        if (!p) continue
        ctx.beginPath()
        ctx.arc(p[0], p[1], 2.2 * unit, 0, 2 * Math.PI)
        ctx.fill()
      }
      const box = found.boxes[lo]
      if (box) {
        // the corners of the box
        const [x1, y1, x2, y2] = box
        const c = Math.min(x2 - x1, y2 - y1) * 0.18
        ctx.lineWidth = 1.5 * unit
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
    }
    if (Math.abs(found.frames[lo] - frame) <= 2 && ballShown.value) {
      const ball = found.ball[lo]
      if (ball) {
        ctx.strokeStyle = '#fff36b'
        ctx.lineWidth = 2 * unit
        ctx.beginPath()
        ctx.arc(ball[0], ball[1], Math.max(ball[2] / 2 + 3 * unit, 5 * unit), 0, 2 * Math.PI)
        ctx.stroke()
      }
    }
  }
  // where the owner clicked the goalkeeper, on the frames around the click
  ctx.strokeStyle = '#5cf2a6'
  ctx.lineWidth = 2 * unit
  for (const pin of pins.value) {
    if (Math.abs(pin.frame - frame) > 4) continue
    ctx.beginPath()
    ctx.arc(pin.x, pin.y, 9 * unit, 0, 2 * Math.PI)
    ctx.stroke()
  }
  const origin = selected.value && originOf(selected.value)
  if (origin && playing.value === selected.value?.id) {
    ctx.strokeStyle = '#ffb547'
    ctx.beginPath()
    ctx.moveTo(origin[0] - 8 * unit, origin[1])
    ctx.lineTo(origin[0] + 8 * unit, origin[1])
    ctx.moveTo(origin[0], origin[1] - 8 * unit)
    ctx.lineTo(origin[0], origin[1] + 8 * unit)
    ctx.stroke()
  }
}
let raf = 0
const loop = () => {
  draw()
  raf = requestAnimationFrame(loop)
}
onMounted(() => (raf = requestAnimationFrame(loop)))
onUnmounted(() => cancelAnimationFrame(raf))

// ---- corrections ------------------------------------------------------------------------------------------
const SAME_S = 0.05
const added = (action: Action) => corrections.value.find((c) => c.add && Math.abs(c.t - action.t) <= SAME_S)
const changed = (action: Action) => corrections.value.some((c) => c.set && Math.abs(c.t - action.t) <= SAME_S)
const originOf = (action: Action): [number, number] | null => {
  const own = corrections.value.find((c) => c.set && Math.abs(c.t - action.t) <= SAME_S)?.set?.origin_px
  return Array.isArray(own) ? (own as [number, number]) : null
}

async function save(after?: () => void) {
  saving.value = true
  error.value = ''
  try {
    const answer = await api.review(props.session, { corrections: corrections.value, pins: pins.value })
    corrections.value = [...answer.session.corrections]
    pins.value = [...answer.session.pins]
    if (answer.results) doc.value = answer.results
    tracks.clear() // the goalkeeper followed may have changed
    reload()
    await nextTick()
    after?.()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
function change(action: Action, changes: Record<string, unknown>, after?: () => void) {
  const own = added(action)
  if (own) own.add = { ...own.add, ...changes }
  else {
    const before = corrections.value.find((c) => c.set && Math.abs(c.t - action.t) <= SAME_S)
    if (before) before.set = { ...before.set, ...changes }
    else corrections.value.push({ t: action.t, set: changes })
  }
  return save(after)
}
function undo(action: Action) {
  corrections.value = corrections.value.filter((c) => Math.abs(c.t - action.t) > SAME_S)
  if (added(action)) selectedT.value = null
  return save()
}
/** says how an action ended, then goes to the next one still to confirm */
function outcome(action: Action, value: string) {
  const reviewing = filter.value === 'ask' || action.outcome === 'unknown'
  const following =
    toConfirm.value.find((a) => a.t > action.t + 0.01) || toConfirm.value.find((a) => a.id !== action.id)
  change(action, { outcome: value }, () => {
    if (reviewing && following) {
      const next = actions.value.find((a) => Math.abs(a.t - following.t) <= 0.8)
      if (next) go(next)
    }
  })
}
function addHere() {
  if (!video.value) return
  const at = Math.round(video.value.currentTime * 1000) / 1000
  corrections.value.push({ t: at, add: { kind: 'dive', outcome: 'unknown' } })
  selectedT.value = at
  save()
}
function strikeNow(action: Action) {
  if (!video.value) return
  change(action, { strike_s: Math.round(video.value.currentTime * 1000) / 1000 })
}

// clicks on the picture: the goalkeeper, or where the ball was struck from
const mode = ref<null | 'pin' | 'origin'>(null)
function pick(event: MouseEvent) {
  if (!mode.value || !video.value || !canvas.value) return
  const box = canvas.value.getBoundingClientRect()
  const x = ((event.clientX - box.left) / box.width) * size.value[0]
  const y = ((event.clientY - box.top) / box.height) * size.value[1]
  if (mode.value === 'pin') {
    pins.value.push({ frame: Math.round(video.value.currentTime * fps.value), x, y })
    mode.value = null
    save()
  } else if (selected.value) {
    const action = selected.value
    mode.value = null
    change(action, { origin_px: [Math.round(x), Math.round(y)] })
  }
}
function aim(what: 'pin' | 'origin') {
  mode.value = mode.value === what ? null : what
  if (mode.value) video.value?.pause()
}
const sequenceOf = (time: number) => props.info.sequences.find((s) => time >= s.start_s && time < s.end_s) || null
const pinsHere = computed(() => {
  const here = sequenceOf(now.value)
  return here ? pins.value.filter((p) => p.frame / fps.value >= here.start_s && p.frame / fps.value < here.end_s) : []
})
function clearPins() {
  const drop = new Set(pinsHere.value)
  pins.value = pins.value.filter((p) => !drop.has(p))
  save()
}
/** the view of an action has its goal marked: the shot can be placed on the pitch */
const viewOf = (action: Action) => props.info.sequences.find((s) => s.id === action.sequence)?.view
const marked = (action: Action) => !!props.info.views.find((v) => v.id === viewOf(action))?.marked

// ---- the 3D replay of an action: from just before the strike to just after the move, on its own sequence ------
const replay3d = ref<{ t0: number; t1: number; title: string; view: number | null | undefined } | null>(null)
function open3d(action: Action) {
  video.value?.pause()
  replay3d.value = {
    t0: Math.max(0, (action.shot?.t ?? action.t) - BEFORE_S),
    t1: action.end_s + AFTER_S,
    title: title(action),
    view: viewOf(action),
  }
}
function markGoal() {
  const view = replay3d.value?.view
  router.push({
    name: 'goalkeeper-session',
    params: { id: props.session, tab: 'goal', ...(view ? { arg: String(view) } : {}) },
  })
}

// keys: 1 save, 2 goal, 3 off target, R replay, N next to confirm
function key(event: KeyboardEvent) {
  const target = event.target as HTMLElement
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName) || event.ctrlKey || event.metaKey || event.altKey) return
  const action = selected.value
  const k = event.key.toLowerCase()
  if (action && action.kind !== 'distribution' && ['1', '2', '3'].includes(k)) {
    outcome(action, { '1': 'save', '2': 'goal', '3': 'off_target' }[k] as string)
  } else if (k === 'r') replay()
  else if (k === 'n') {
    const next = toConfirm.value.find((a) => !action || a.t > action.t + 0.01) || toConfirm.value[0]
    if (next) go(next)
  } else return
  event.preventDefault()
}
onMounted(() => window.addEventListener('keydown', key))
onUnmounted(() => window.removeEventListener('keydown', key))

const KINDS = ['dive', 'block', 'jump', 'catch', 'distribution']
const SIDES = ['left', 'centre', 'right']
const HEIGHTS = ['low', 'mid', 'high']
const measures = computed(() => {
  const a = selected.value
  if (!a) return []
  const k = a.keeper
  const rows: { label: string; value: string }[] = []
  const add = (name: string, value: string | null | undefined) =>
    value != null && value !== '–' && rows.push({ label: t(`goalkeeper.measure.${name}`), value })
  if (a.kind === 'distribution') {
    add('hold', k.hold_s != null ? seconds(k.hold_s) : null)
    return rows
  }
  add('reaction', k.reaction_s != null ? seconds(k.reaction_s) : null)
  add('move', k.move_s != null ? seconds(k.move_s) : null)
  add('reach', k.reach_m != null ? metres(k.reach_m) : null)
  add('reachHeight', k.reach_height_m != null && k.reach_height_m > 0.05 ? metres(k.reach_height_m) : null)
  add('recovery', k.recovery_s != null ? seconds(k.recovery_s) : null)
  add('stance', k.stance_m != null ? metres(k.stance_m, 2) : null)
  if (a.position) {
    add('depth', metres(a.position.depth_m))
    add('shotFrom', a.position.ball_m != null ? metres(a.position.ball_m) : null)
    add('offLine', a.position.off_line_m != null ? metres(Math.abs(a.position.off_line_m), 2) : null)
  }
  return rows
})
</script>

<template>
  <div class="stack">
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="info.status !== 'analysed'" class="notice">{{ t('goalkeeper.video.notYet') }}</p>
    <div v-if="doc && toConfirm.length" class="notice warn confirm">
      <span>{{ t('goalkeeper.video.toConfirm', toConfirm.length) }}</span>
      <button
        class="btn sm primary"
        @click="
          () => {
            filter = 'ask'
            go(toConfirm[0])
          }
        "
      >
        {{ t('goalkeeper.video.startReview') }}
      </button>
    </div>

    <ReviewLayout :side="!!doc">
      <div class="stage" :class="{ aiming: !!mode }">
        <video ref="video" :src="info.video.url" controls playsinline preload="metadata"></video>
        <canvas ref="canvas" :class="{ live: !!mode }" @click="pick"></canvas>
        <div v-if="mode" class="aim-help">
          {{ t(mode === 'pin' ? 'goalkeeper.video.pinHelp' : 'goalkeeper.video.originHelp') }}
        </div>
      </div>
      <div class="spread bar">
        <div class="row">
          <button class="btn sm" :title="t('goalkeeper.video.previous')" @click="neighbour(-1)">⏮</button>
          <button class="btn sm" :disabled="!selected" @click="replay">↺ {{ t('goalkeeper.video.replay') }}</button>
          <button
            class="btn sm"
            :disabled="!selected"
            :title="selected && !marked(selected) ? t('goalkeeper.replay.needsGoal') : t('goalkeeper.replay.openHint')"
            @click="selected && open3d(selected)"
          >
            3D
          </button>
          <button class="btn sm" :title="t('goalkeeper.video.next')" @click="neighbour(1)">⏭</button>
          <span class="sep"></span>
          <button class="btn sm ghost" :title="t('goalkeeper.video.frameBack')" @click="step(-1)">−1</button>
          <button class="btn sm ghost" :title="t('goalkeeper.video.frameForward')" @click="step(1)">+1</button>
          <div class="seg sm">
            <button v-for="v in [0.25, 0.5, 1]" :key="v" :class="{ on: speed === v }" @click="speed = v">
              {{ v }}×
            </button>
          </div>
        </div>
        <div class="row">
          <button
            class="btn sm ghost"
            :class="{ on: skeleton }"
            :aria-pressed="skeleton"
            :title="t('goalkeeper.video.skeletonHelp')"
            @click="skeleton = !skeleton"
          >
            {{ t('goalkeeper.video.skeleton') }}
          </button>
          <button
            class="btn sm ghost"
            :class="{ on: ballShown }"
            :aria-pressed="ballShown"
            :title="t('goalkeeper.video.ballHelp')"
            @click="ballShown = !ballShown"
          >
            {{ t('goalkeeper.video.ball') }}
          </button>
          <button class="btn sm ghost" :class="{ on: mode === 'pin' }" @click="aim('pin')">
            {{ t('goalkeeper.video.pin') }}
          </button>
          <button v-if="pinsHere.length" class="btn sm ghost" @click="clearPins">
            {{ t('goalkeeper.video.clearPins', pinsHere.length) }}
          </button>
          <button class="btn sm ghost" :disabled="saving" @click="addHere">+ {{ t('goalkeeper.video.add') }}</button>
        </div>
      </div>

      <template #side>
        <header class="list-head">
          <div class="seg sm filters">
            <button
              v-for="f in ['all', 'ask', 'save', 'goal'] as Filter[]"
              :key="f"
              :class="{ on: filter === f }"
              @click="filter = f"
            >
              {{ t(`goalkeeper.video.filter.${f}`) }} <small>{{ count(f) }}</small>
            </button>
          </div>
        </header>
        <ul class="list">
          <li v-if="!shown.length" class="muted empty">{{ t('goalkeeper.video.none') }}</li>
          <ReviewRow
            v-for="a in shown"
            :key="a.id"
            :time="clock(a.t)"
            :colour="COLOUR[a.ignored || a.replay_of ? 'plain' : tone(a)]"
            :now="playing === a.id"
            :strong="selected?.id === a.id"
            :mark="changed(a) || added(a) ? 'reviewed' : null"
            :mark-title="t('goalkeeper.video.corrected')"
            :class="{ faded: a.ignored || a.replay_of }"
            @go="go(a)"
          >
            {{ title(a) }}
            <small v-if="a.replay_of"> · {{ t('goalkeeper.video.replayOf') }}</small>
            <small v-else-if="a.ignored"> · {{ t('goalkeeper.video.ignored') }}</small>
            <small v-else-if="a.kind !== 'distribution'">
              · {{ t(`goalkeeper.outcome.${a.outcome}`)
              }}<template v-if="a.handling"> ({{ t(`goalkeeper.handling.${a.handling}`) }})</template>
            </small>
          </ReviewRow>
        </ul>
        <small class="keys">{{ t('goalkeeper.video.keys') }}</small>
      </template>

      <template #below>
        <section v-if="selected" class="panel action">
          <header>
            <div class="stack tight">
              <h2>{{ title(selected) }} · {{ clock(selected.t) }}</h2>
              <small v-if="selected.replay_of">{{ t('goalkeeper.video.replayHelp') }}</small>
              <small v-else-if="selected.kind !== 'distribution' && selected.outcome === 'unknown'">{{
                t('goalkeeper.video.unknownHelp')
              }}</small>
            </div>
            <div class="row">
              <button
                v-if="changed(selected) || added(selected)"
                class="btn sm ghost"
                :disabled="saving"
                @click="undo(selected)"
              >
                {{ t(added(selected) ? 'goalkeeper.video.removeAdded' : 'goalkeeper.video.undo') }}
              </button>
            </div>
          </header>

          <div v-if="selected.kind !== 'distribution'" class="row outcome">
            <button
              class="btn big good"
              :class="{ on: selected.outcome === 'save' }"
              :disabled="saving"
              @click="outcome(selected, 'save')"
            >
              {{ t('goalkeeper.outcome.save') }} <kbd>1</kbd>
            </button>
            <button
              class="btn big bad"
              :class="{ on: selected.outcome === 'goal' }"
              :disabled="saving"
              @click="outcome(selected, 'goal')"
            >
              {{ t('goalkeeper.outcome.goal') }} <kbd>2</kbd>
            </button>
            <button
              class="btn big"
              :class="{ on: selected.outcome === 'off_target' }"
              :disabled="saving"
              @click="outcome(selected, 'off_target')"
            >
              {{ t('goalkeeper.outcome.off_target') }} <kbd>3</kbd>
            </button>
            <div v-if="selected.outcome === 'save'" class="seg sm">
              <button
                v-for="h in ['caught', 'parried']"
                :key="h"
                :class="{ on: selected.handling === h }"
                @click="change(selected, { handling: h })"
              >
                {{ t(`goalkeeper.handling.${h}`) }}
              </button>
            </div>
          </div>

          <div class="fields">
            <label class="field">
              {{ t('goalkeeper.video.kind') }}
              <select
                :value="selected.kind"
                @change="change(selected, { kind: ($event.target as HTMLSelectElement).value })"
              >
                <option v-for="k in KINDS" :key="k" :value="k">{{ t(`goalkeeper.kind.${k}`) }}</option>
              </select>
            </label>
            <label class="field">
              {{ t('goalkeeper.video.side') }}
              <div class="seg sm">
                <button
                  v-for="s in SIDES"
                  :key="s"
                  :class="{ on: selected.side === s }"
                  @click="change(selected, { side: s })"
                >
                  {{ t(`goalkeeper.side.${s}`) }}
                </button>
              </div>
            </label>
            <label v-if="selected.kind !== 'distribution'" class="field">
              {{ t('goalkeeper.video.height') }}
              <div class="seg sm">
                <button
                  v-for="h in HEIGHTS"
                  :key="h"
                  :class="{ on: selected.height === h }"
                  @click="change(selected, { height: h })"
                >
                  {{ t(`goalkeeper.height.${h}`) }}
                </button>
              </div>
            </label>
          </div>

          <div class="row">
            <button
              v-if="selected.kind !== 'distribution'"
              class="btn sm"
              :disabled="saving"
              @click="strikeNow(selected)"
            >
              {{ t('goalkeeper.video.strikeNow') }}
            </button>
            <small v-if="selected.shot?.source === 'user'">{{
              t('goalkeeper.video.strikeAt', { time: clock(selected.shot.t) })
            }}</small>
            <button
              v-if="selected.kind !== 'distribution' && marked(selected)"
              class="btn sm"
              :class="{ on: mode === 'origin' }"
              @click="aim('origin')"
            >
              {{ t('goalkeeper.video.origin') }}
            </button>
            <button v-if="selected.replay_of" class="btn sm ghost" @click="change(selected, { replay: false })">
              {{ t('goalkeeper.video.notReplay') }}
            </button>
            <button class="btn sm ghost" @click="change(selected, { ignore: !selected.ignored })">
              {{ t(selected.ignored ? 'goalkeeper.video.keep' : 'goalkeeper.video.ignore') }}
            </button>
          </div>

          <div class="details">
            <dl v-if="measures.length" class="measures">
              <div v-for="m in measures" :key="m.label">
                <dt>{{ m.label }}</dt>
                <dd>{{ m.value }}</dd>
              </div>
            </dl>
            <AngleDiagram v-if="doc && selected.position" :goal="doc.match.goal" :position="selected.position" />
            <ul v-if="selected.notes.length" class="notes">
              <li
                v-for="n in selected.notes"
                :key="n.id"
                :class="n.good === true ? 'good' : n.good === false ? 'bad' : ''"
              >
                {{ said(n.text) }}
              </li>
            </ul>
          </div>
          <small v-if="selected.keeper.scale === 'body'" class="muted">{{ t('goalkeeper.video.bodyScale') }}</small>
          <small v-else-if="selected.position?.source === 'size'" class="muted">{{
            t('goalkeeper.video.bySize')
          }}</small>
        </section>
        <p v-else-if="doc" class="muted">{{ t('goalkeeper.video.pick') }}</p>
      </template>
    </ReviewLayout>
    <Replay3D
      v-if="replay3d"
      :session="session"
      :t0="replay3d.t0"
      :t1="replay3d.t1"
      :title="replay3d.title"
      @close="replay3d = null"
      @mark-goal="markGoal"
    />
  </div>
</template>

<style scoped>
.tight {
  gap: 3px;
}
.confirm {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.stage {
  position: relative;
  background: #000;
  border-radius: var(--radius);
  overflow: hidden;
  line-height: 0;
}
.stage video {
  width: 100%;
  max-height: calc(100vh - 220px);
  display: block;
}
.stage canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
  pointer-events: none;
}
.stage canvas.live {
  pointer-events: auto;
  cursor: crosshair;
}
.aim-help {
  position: absolute;
  left: 50%;
  top: 12px;
  transform: translateX(-50%);
  background: rgba(4, 18, 28, 0.9);
  border: 1px solid var(--orange);
  border-radius: var(--radius);
  padding: 8px 12px;
  font-size: 14px;
  line-height: 1.3;
  pointer-events: none;
  max-width: 80%;
  text-align: center;
}
.bar .sep {
  width: 8px;
}
.btn.on {
  border-color: var(--orange);
  color: var(--orange);
}
.list-head {
  display: block;
}
.filters {
  width: 100%;
}
.filters button {
  flex: 1;
}
.list {
  list-style: none;
  margin: 0;
  padding: 0;
  overflow-y: auto;
  min-height: 0;
  display: grid;
  align-content: start;
  gap: 1px;
}
.list .empty {
  padding: 12px 8px;
}
.list :deep(.faded) {
  opacity: 0.5;
}
.keys {
  font-size: 12px;
}
.outcome .btn.big {
  padding: 10px 18px;
  font-size: 15px;
  font-weight: 700;
}
.outcome kbd {
  margin-left: 6px;
  opacity: 0.7;
  background: none;
  border: 1px solid currentColor;
  color: inherit;
}
.outcome .good.on {
  background: var(--accent-2);
  border-color: var(--accent-2);
  color: #04121c;
}
.outcome .bad.on {
  background: var(--danger);
  border-color: var(--danger);
  color: #fff;
}
.fields {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(190px, max-content));
}
.details {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
  align-items: start;
}
.measures {
  margin: 0;
  display: grid;
  gap: 6px;
}
.measures div {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 4px;
  font-size: 14px;
}
.measures dt {
  color: var(--muted);
}
.measures dd {
  margin: 0;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.notes {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
  font-size: 14px;
}
.notes li {
  padding: 6px 10px;
  border-left: 3px solid var(--line);
  background: rgba(255, 255, 255, 0.03);
  border-radius: 0 var(--radius) var(--radius) 0;
}
.notes li.good {
  border-left-color: var(--accent-2);
}
.notes li.bad {
  border-left-color: var(--orange);
}
</style>
