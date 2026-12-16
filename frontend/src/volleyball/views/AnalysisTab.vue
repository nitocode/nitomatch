<script setup lang="ts">
// The analysis of a match. Before it is done: start it, follow its steps, stop it. Once done: the video with
// what the analysis saw drawn over it (players, ball), a live plan of the court, and the rallies beside it. The
// owner checks them: who won, why, who served; a rally can be ignored, added, its start and end moved, and the
// touches of a rally given their kind and player. Each change is saved at once and the results follow. Drawing
// tools freeze the picture for a coach's diagram. At the bottom: what was said of the match.
import { computed, inject, nextTick, reactive, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import AnnotateLayer from '../../components/AnnotateLayer.vue'
import EditorFrame from '../../components/match/EditorFrame.vue'
import ReviewLayout from '../../components/match/ReviewLayout.vue'
import ReviewRow from '../../components/match/ReviewRow.vue'
import { followLine } from '../../lib/review'
import JobPanel from '../components/JobPanel.vue'
import LivePlan from '../components/LivePlan.vue'
import MatchSettings from '../components/MatchSettings.vue'
import TrackedVideo from '../components/TrackedVideo.vue'
import {
  api,
  isAdded,
  isRallyCorrection,
  isRunning,
  isTouchCorrection,
  ralliesOf,
  REASONS,
  TEAMS,
  TOUCH_KINDS,
  touchesOf,
  type AddedRally,
  type Correction,
  type MatchInfo,
  type Rally,
  type RallyChanges,
  type RallyCorrection,
  type Reason,
  type ShownFrame,
  type Team,
  type Touch,
  type TouchChanges,
  type TouchCorrection,
} from '../lib/api'
import { clock, kmh, metres, playerLabel, reasonLabel, score, seconds, teamColour, teamName } from '../lib/format'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t } = useI18n()
const reload = inject<() => Promise<void>>('reload', async () => {})
const store = useResults()
const doc = store.doc
/** why there are no results to show */
const noResults = store.error
const error = ref('')

// ---- the analysis itself ----------------------------------------------------------------------------------
const busy = ref(false)
const job = computed(() => (props.info.job && props.info.job.kind !== 'video' ? props.info.job : null))
const running = computed(() => isRunning(job.value))
const analysed = computed(() => props.info.status === 'analysed')
const marked = computed(() => props.info.views.some((v) => v.marked))
const to = (tab: string) => ({ name: 'volleyball-match', params: { id: props.match, tab } })

async function start(redo = false) {
  if (redo && !confirm(t('volleyball.analysis.confirmRedo'))) return
  busy.value = true
  error.value = ''
  try {
    await api.analyse(props.match, redo)
    await reload()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
async function stop() {
  if (!job.value) return
  await api.cancel(job.value.id).catch((e) => (error.value = (e as Error).message))
  await reload()
}

// ---- the rallies ------------------------------------------------------------------------------------------
type Filter = 'all' | 'doubt'
const filter = ref<Filter>('all')
const rallies = computed(() => ralliesOf(doc.value))
const touches = computed(() => touchesOf(doc.value))
const doubtful = (r: Rally) => !r.ignored && !r.confident && !r.reviewed
const toCheck = computed(() => rallies.value.filter(doubtful))
const shown = computed(() => (filter.value === 'doubt' ? toCheck.value : rallies.value))
const names = computed(() => Object.fromEntries((doc.value?.players || []).map((p) => [p.id, playerLabel(p)])))
const nameOf = (id: string | null) => (id ? names.value[id] || id : '')
const roster = computed(() =>
  TEAMS.map((team) => ({ team, players: (doc.value?.players || []).filter((p) => p.team === team) })),
)

// ---- the video --------------------------------------------------------------------------------------------
const player = ref<InstanceType<typeof TrackedVideo> | null>(null)
const now = ref(0)
const frame = shallowRef<ShownFrame | null>(null)
const show = reactive({ boxes: true, labels: true, ball: true, plan: true, arrows: true })
const speed = ref(1)
const BEFORE_S = 1.2 // a rally is played from this long before its serve...
const AFTER_S = 1.5 // ...to this long after its last ball
const NEAR_S = 0.8
const selectedT = ref<number | null>(null)
const nearest = (at: number): Rally | null => {
  let best: Rally | null = null
  for (const r of rallies.value)
    if (Math.abs(r.t - at) <= NEAR_S && (!best || Math.abs(r.t - at) < Math.abs(best.t - at))) best = r
  return best
}
const selected = computed<Rally | null>(() => (selectedT.value == null ? null : nearest(selectedT.value)))
/** the rally the video is on */
const onScreen = computed(() => rallies.value.find((r) => now.value >= r.t - 0.4 && now.value <= r.end_t + 0.4) || null)
const current = computed(() => (onScreen.value ? shown.value.findIndex((r) => r.id === onScreen.value?.id) : -1))
/** the score when the picture shown was filmed */
const scoreNow = computed(() => {
  let last: Rally | null = null
  for (const r of rallies.value) if (!r.ignored && r.score_after && r.end_t <= now.value) last = r
  return last?.score_after || { A: 0, B: 0 }
})
const list = ref<HTMLElement | null>(null)
const editing = ref<number | null>(null)
followLine(list, current, () => editing.value != null)

function go(rally: Rally, play = true) {
  selectedT.value = rally.t
  setDrawing(false)
  if (play) player.value?.playSpan(rally.t - BEFORE_S, rally.end_t + AFTER_S)
  else player.value?.seek(rally.t - BEFORE_S)
}
const replay = () => selected.value && go(selected.value)
function neighbour(by: number) {
  const all = shown.value
  if (!all.length) return
  const here = selected.value || onScreen.value
  const at = here ? all.findIndex((r) => r.id === here.id) : -1
  const next = all[Math.min(all.length - 1, Math.max(0, at + by))]
  if (next) go(next)
}
const frameStep = (by: number) => player.value?.step(by / (props.info.fps || 30))
watch(speed, (v) => {
  const el = player.value?.video
  if (el) el.playbackRate = v
})

// ---- drawing on the frozen picture ------------------------------------------------------------------------
const drawing = ref(false)
const annot = ref<InstanceType<typeof AnnotateLayer> | null>(null)
function setDrawing(on: boolean) {
  drawing.value = on
  if (on) player.value?.video?.pause()
}
async function capture() {
  const blob = await player.value?.capture(drawing.value ? (x, w, h) => annot.value?.paint(x, w, h) : undefined)
  if (!blob) return
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `nitomatch-${props.match}-${now.value.toFixed(1).replace('.', 's')}.png`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}

// ---- corrections ------------------------------------------------------------------------------------------
const corrections = ref<Correction[]>([...props.info.corrections])
const saving = ref(false)
const SAME_S = 0.05
const round = (v: number) => Math.round(v * 1000) / 1000
const clone = () => JSON.parse(JSON.stringify(corrections.value)) as Correction[]
const same = (a: number, b: number) => Math.abs(a - b) <= SAME_S
const addedIn = (all: Correction[], r: Rally) => all.find((c): c is AddedRally => isAdded(c) && same(c.t, r.t))
// a rally is named by the time it was found at, even once its start was moved
const changeIn = (all: Correction[], r: Rally) =>
  all.find(
    (c): c is RallyCorrection =>
      isRallyCorrection(c) && (same(c.t, r.t) || (c.set.start != null && same(c.set.start, r.t))),
  )
const touchIn = (all: Correction[], x: Touch) =>
  all.find((c): c is TouchCorrection => isTouchCorrection(c) && same(c.touch, x.t))
const corrected = (r: Rally) => !!addedIn(corrections.value, r) || !!changeIn(corrections.value, r)

async function save(next: Correction[], after?: () => void) {
  saving.value = true
  error.value = ''
  try {
    const answer = await api.review(props.match, next)
    corrections.value = [...answer.match.corrections]
    if (answer.results) store.set(answer.results)
    reload()
    await nextTick()
    after?.()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
function change(rally: Rally, changes: RallyChanges, after?: () => void) {
  let next = clone()
  const own = addedIn(next, rally)
  if (own) {
    if (changes.ignored) next = next.filter((c) => c !== own)
    else {
      if (changes.start != null) own.t = changes.start
      if (changes.end != null) own.add.end = changes.end
      if ('winner' in changes) own.add.winner = changes.winner ?? null
      if (changes.reason) own.add.reason = changes.reason
      if (changes.serving) own.add.serving = changes.serving
    }
  } else {
    const before = changeIn(next, rally)
    if (before) before.set = { ...before.set, ...changes }
    else next.push({ t: rally.t, set: changes })
  }
  if (changes.start != null && selectedT.value != null && same(selectedT.value, rally.t))
    selectedT.value = changes.start
  return save(next, after)
}
function undo(rally: Rally) {
  const next = clone()
  const own = addedIn(next, rally) || changeIn(next, rally)
  editing.value = null
  return save(next.filter((c) => c !== own))
}
/** says who won a rally, then goes to the next one still to check */
function won(rally: Rally, team: Team) {
  const following = toCheck.value.find((r) => r.t > rally.t + 0.01) || toCheck.value.find((r) => r.id !== rally.id)
  const reviewing = doubtful(rally)
  change(rally, { winner: team }, () => {
    if (!reviewing || !following) return
    const next = nearest(following.t)
    if (next) go(next)
  })
}
function addHere() {
  const at = round(now.value)
  const next = clone()
  next.push({ t: at, add: { end: round(at + 6), winner: null } })
  selectedT.value = at
  save(next, () => {
    const made = nearest(at)
    if (made) edit(made)
  })
}

// the editor of a rally
const draft = reactive({
  winner: '' as Team | '',
  reason: 'unknown' as Reason,
  serving: '' as Team | '',
  ignored: false,
  start: 0,
  end: 0,
})
function edit(rally: Rally) {
  if (editing.value != null && same(editing.value, rally.t)) {
    editing.value = null
    return
  }
  editing.value = rally.t
  selectedT.value = rally.t
  Object.assign(draft, {
    winner: rally.winner || '',
    reason: rally.reason,
    serving: rally.serving || '',
    ignored: !!rally.ignored,
    start: rally.t,
    end: rally.end_t,
  })
}
function saveEdit(rally: Rally) {
  const changes: RallyChanges = {}
  if ((draft.winner || null) !== rally.winner) changes.winner = draft.winner || null
  if (draft.reason !== rally.reason) changes.reason = draft.reason
  if (draft.serving && draft.serving !== rally.serving) changes.serving = draft.serving
  if (draft.ignored !== !!rally.ignored) changes.ignored = draft.ignored
  if (Math.abs(draft.start - rally.t) > 0.01) changes.start = round(draft.start)
  if (Math.abs(draft.end - rally.end_t) > 0.01) changes.end = round(draft.end)
  editing.value = null
  if (Object.keys(changes).length) change(rally, changes)
}
const draftOk = computed(() => draft.end > draft.start + 0.2)
const isOpen = (r: Rally) => editing.value != null && same(editing.value, r.t)

// the touches of the rally selected
const rallyTouches = computed(() => (selected.value ? touches.value.filter((x) => x.rally === selected.value?.id) : []))
const hidden = computed(() => {
  const r = selected.value
  if (!r) return []
  return corrections.value.filter(
    (c): c is TouchCorrection =>
      isTouchCorrection(c) && !!c.set.ignored && c.touch >= r.t - 1 && c.touch <= r.end_t + 1,
  )
})
function changeTouch(touch: Touch, changes: TouchChanges) {
  const next = clone()
  const before = touchIn(next, touch)
  if (before) before.set = { ...before.set, ...changes }
  else next.push({ touch: touch.t, set: changes })
  save(next)
}
function restoreTouches() {
  const drop = new Set(hidden.value.map((c) => c.touch))
  save(clone().filter((c) => !(isTouchCorrection(c) && c.set.ignored && drop.has(c.touch))))
}
const pick = (event: Event) => (event.target as HTMLSelectElement).value

// what a line of the list says
const line = (r: Rally) => {
  if (r.ignored) return t('volleyball.analysis.ignored')
  if (!r.winner) return t('volleyball.analysis.noWinner')
  const by = r.by ? ` · ${nameOf(r.by)}` : ''
  return `${score(r.score_after)} · ${reasonLabel(r)}${by}`
}
</script>

<template>
  <div class="stack big">
    <p v-if="error" class="error-box">{{ error }}</p>

    <!-- not analysed yet: the analysis, and the court to mark -->
    <section v-if="!analysed" class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('volleyball.analysis.title') }}</h2>
          <small v-if="running">{{ t('volleyball.analysis.runningHelp') }}</small>
          <small v-else-if="info.status === 'detected'">{{ t('volleyball.analysis.detectedHelp') }}</small>
          <small v-else>{{ t('volleyball.analysis.startHelp') }}</small>
        </div>
        <div class="row">
          <button v-if="running" class="btn danger" type="button" @click="stop">
            {{ t('volleyball.analysis.stop') }}
          </button>
          <button v-else class="btn primary" type="button" :disabled="busy" @click="start(false)">
            {{ t(info.status === 'new' ? 'volleyball.analysis.start' : 'volleyball.analysis.resume') }}
          </button>
        </div>
      </header>
      <JobPanel :job="job" />
      <p v-if="!marked" class="notice warn">
        {{ t('volleyball.analysis.markCourt') }}
        <RouterLink :to="to('court')">{{ t('volleyball.analysis.toCourt') }} →</RouterLink>
      </p>
      <p v-else-if="info.status === 'detected' && !running && noResults" class="notice warn">{{ noResults }}</p>
    </section>

    <!-- analysed: the video and its rallies -->
    <template v-else>
      <p v-if="noResults && !doc" class="error-box">{{ noResults }}</p>
      <p v-else-if="!doc" class="muted">{{ t('volleyball.loading') }}</p>
      <ReviewLayout v-else :side="true">
        <TrackedVideo
          ref="player"
          :match="match"
          :src="info.video.url"
          :size="info.size"
          :teams="info.teams"
          :names="names"
          :boxes="show.boxes"
          :labels="show.labels"
          :ball="show.ball"
          @time="now = $event"
          @frame="frame = $event"
        >
          <AnnotateLayer v-if="drawing" ref="annot" @close="setDrawing(false)" @download="capture" />
        </TrackedVideo>

        <div class="controls">
          <div class="board">
            <span :style="{ color: teamColour(info.teams, 'A') }">{{ teamName(info.teams, 'A') }}</span>
            <b>{{ scoreNow.A }}</b>
            <span class="muted">–</span>
            <b>{{ scoreNow.B }}</b>
            <span :style="{ color: teamColour(info.teams, 'B') }">{{ teamName(info.teams, 'B') }}</span>
          </div>
          <div class="row">
            <button class="btn sm" type="button" :title="t('volleyball.analysis.previous')" @click="neighbour(-1)">
              ⏮
            </button>
            <button class="btn sm" type="button" :disabled="!selected" @click="replay">
              ↺ {{ t('volleyball.analysis.replay') }}
            </button>
            <button class="btn sm" type="button" :title="t('volleyball.analysis.next')" @click="neighbour(1)">⏭</button>
            <button
              class="btn sm ghost"
              type="button"
              :title="t('volleyball.analysis.frameBack')"
              @click="frameStep(-1)"
            >
              ‹
            </button>
            <button class="btn sm ghost" type="button" :title="t('volleyball.analysis.frameOn')" @click="frameStep(1)">
              ›
            </button>
            <div class="seg sm" role="group" :aria-label="t('volleyball.analysis.speed')">
              <button
                v-for="v in [0.25, 0.5, 1]"
                :key="v"
                type="button"
                :class="{ on: speed === v }"
                @click="speed = v"
              >
                ×{{ v }}
              </button>
            </div>
            <button
              class="btn sm"
              type="button"
              :class="{ active: drawing }"
              :title="t('volleyball.analysis.drawHint')"
              @click="setDrawing(!drawing)"
            >
              ✏️ {{ t('volleyball.analysis.draw') }}
            </button>
            <button class="btn sm ghost" type="button" :title="t('volleyball.analysis.captureHint')" @click="capture">
              📷
            </button>
          </div>
          <div class="row toggles">
            <label v-for="k in ['boxes', 'labels', 'ball', 'plan', 'arrows'] as const" :key="k" class="check small">
              <input v-model="show[k]" type="checkbox" />{{ t(`volleyball.analysis.show.${k}`) }}
            </label>
          </div>
        </div>

        <template #side>
          <div class="stack">
            <div class="spread">
              <h2>{{ t('volleyball.analysis.rallies') }}</h2>
              <div class="seg sm">
                <button type="button" :class="{ on: filter === 'all' }" @click="filter = 'all'">
                  {{ t('volleyball.analysis.all') }} · {{ rallies.length }}
                </button>
                <button type="button" :class="{ on: filter === 'doubt' }" @click="filter = 'doubt'">
                  {{ t('volleyball.analysis.toCheck') }} · {{ toCheck.length }}
                </button>
              </div>
            </div>
            <small>{{ t('volleyball.analysis.ralliesHelp') }}</small>
          </div>
          <ul ref="list" class="rows">
            <ReviewRow
              v-for="(r, k) in shown"
              :key="r.id + ':' + r.t"
              :time="clock(r.t)"
              :colour="r.ignored ? 'var(--dim)' : teamColour(info.teams, r.winner)"
              :now="k === current"
              :strong="selected?.id === r.id"
              editable
              :open="isOpen(r)"
              :mark="corrected(r) || r.reviewed ? 'reviewed' : doubtful(r) ? 'pending' : null"
              :mark-title="
                t(corrected(r) || r.reviewed ? 'volleyball.analysis.reviewed' : 'volleyball.analysis.doubtful')
              "
              :edit-label="t('volleyball.analysis.correct')"
              :class="{ off: r.ignored }"
              @go="go(r)"
              @edit="edit(r)"
            >
              {{ line(r) }}
              <small v-if="!r.ignored" class="sub">
                <template v-if="r.serving"
                  >{{ t('volleyball.analysis.serves', { team: teamName(info.teams, r.serving) }) }} · </template
                >{{ seconds(r.duration_s) }} · {{ t('volleyball.analysis.touches', r.touches) }}
              </small>
              <template #editor>
                <EditorFrame
                  :saving="saving"
                  :can-save="draftOk"
                  :undo="corrected(r)"
                  @save="saveEdit(r)"
                  @cancel="editing = null"
                  @undo="undo(r)"
                >
                  <div class="field">
                    <span>{{ t('volleyball.analysis.winner') }}</span>
                    <div class="seg sm">
                      <button
                        v-for="team in TEAMS"
                        :key="team"
                        type="button"
                        :class="{ on: draft.winner === team }"
                        @click="draft.winner = team"
                      >
                        {{ teamName(info.teams, team) }}
                      </button>
                      <button type="button" :class="{ on: draft.winner === '' }" @click="draft.winner = ''">?</button>
                    </div>
                  </div>
                  <div class="field">
                    <label :for="`reason-${r.id}`">{{ t('volleyball.analysis.reason') }}</label>
                    <select :id="`reason-${r.id}`" v-model="draft.reason">
                      <option v-for="x in REASONS" :key="x" :value="x">{{ t(`volleyball.reason.${x}`) }}</option>
                    </select>
                  </div>
                  <div class="field">
                    <span>{{ t('volleyball.analysis.serving') }}</span>
                    <div class="seg sm">
                      <button
                        v-for="team in TEAMS"
                        :key="team"
                        type="button"
                        :class="{ on: draft.serving === team }"
                        @click="draft.serving = team"
                      >
                        {{ teamName(info.teams, team) }}
                      </button>
                    </div>
                  </div>
                  <div class="field">
                    <span>{{ t('volleyball.analysis.begins') }}</span>
                    <div class="row">
                      <b class="at">{{ clock(draft.start) }}</b>
                      <button class="btn sm ghost" type="button" @click="draft.start = round(now)">
                        {{ t('volleyball.analysis.here', { time: clock(now) }) }}
                      </button>
                    </div>
                  </div>
                  <div class="field">
                    <span>{{ t('volleyball.analysis.ends') }}</span>
                    <div class="row">
                      <b class="at">{{ clock(draft.end) }}</b>
                      <button class="btn sm ghost" type="button" @click="draft.end = round(now)">
                        {{ t('volleyball.analysis.here', { time: clock(now) }) }}
                      </button>
                    </div>
                  </div>
                  <template #more>
                    <label class="check small">
                      <input v-model="draft.ignored" type="checkbox" />{{ t('volleyball.analysis.ignore') }}
                    </label>
                    <small v-if="!draftOk" class="bad">{{ t('volleyball.analysis.endAfterStart') }}</small>
                  </template>
                </EditorFrame>
              </template>
            </ReviewRow>
            <li v-if="!shown.length" class="muted none">
              {{ t(filter === 'doubt' ? 'volleyball.analysis.noneToCheck' : 'volleyball.analysis.noRallies') }}
            </li>
          </ul>
          <div class="stack">
            <button class="btn sm" type="button" :disabled="saving" @click="addHere">
              ＋ {{ t('volleyball.analysis.add', { time: clock(now) }) }}
            </button>
            <small v-if="saving">{{ t('volleyball.saving') }}</small>
          </div>
        </template>

        <template #below>
          <div class="under" :class="{ split: show.plan }">
            <section class="panel">
              <template v-if="selected">
                <header>
                  <div class="stack tight">
                    <h3>
                      {{ t('volleyball.analysis.rally', { n: selected.id }) }}
                      <template v-if="selected.winner"> · {{ score(selected.score_after) }}</template>
                    </h3>
                    <small>
                      {{ clock(selected.t) }} → {{ clock(selected.end_t) }} · {{ seconds(selected.duration_s) }} ·
                      {{ t('volleyball.analysis.crossings', selected.crossings) }}
                      <template v-if="selected.landing">
                        ·
                        {{ t(selected.landing.in ? 'volleyball.analysis.landedIn' : 'volleyball.analysis.landedOut') }}
                      </template>
                    </small>
                  </div>
                  <div class="row">
                    <span class="small muted">{{ t('volleyball.analysis.whoWon') }}</span>
                    <button
                      v-for="team in TEAMS"
                      :key="team"
                      class="btn sm"
                      type="button"
                      :class="{ active: selected.winner === team }"
                      :disabled="saving"
                      @click="won(selected, team)"
                    >
                      <i class="dot" :style="{ background: teamColour(info.teams, team) }"></i>
                      {{ teamName(info.teams, team) }}
                    </button>
                  </div>
                </header>
                <div v-if="rallyTouches.length" class="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>{{ t('volleyball.analysis.touch.time') }}</th>
                        <th>{{ t('volleyball.analysis.touch.kind') }}</th>
                        <th>{{ t('volleyball.analysis.touch.player') }}</th>
                        <th class="num">{{ t('volleyball.analysis.touch.speed') }}</th>
                        <th class="num">{{ t('volleyball.analysis.touch.jump') }}</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr v-for="(x, k) in rallyTouches" :key="x.t" :class="{ past: now >= x.t }">
                        <td class="num">{{ k + 1 }}</td>
                        <td>
                          <button class="link" type="button" @click="player?.seek(x.t - 0.3)">{{ clock(x.t) }}</button>
                        </td>
                        <td>
                          <select
                            :value="x.kind"
                            :disabled="saving"
                            :aria-label="t('volleyball.analysis.touch.kind')"
                            @change="changeTouch(x, { kind: pick($event) as Touch['kind'] })"
                          >
                            <option v-for="kind in TOUCH_KINDS" :key="kind" :value="kind">
                              {{ t(`volleyball.touch.${kind}`) }}
                            </option>
                          </select>
                        </td>
                        <td>
                          <select
                            :value="x.player || ''"
                            :disabled="saving"
                            :aria-label="t('volleyball.analysis.touch.player')"
                            @change="changeTouch(x, { player: pick($event) || null })"
                          >
                            <option value="">?</option>
                            <optgroup v-for="g in roster" :key="g.team" :label="teamName(info.teams, g.team)">
                              <option v-for="p in g.players" :key="p.id" :value="p.id">{{ playerLabel(p) }}</option>
                            </optgroup>
                          </select>
                        </td>
                        <td class="num">{{ kmh(x.speed_kmh) }}</td>
                        <td class="num">{{ metres(x.jump_height_m, 2) }}</td>
                        <td>
                          <button
                            class="btn sm ghost"
                            type="button"
                            :disabled="saving"
                            :title="t('volleyball.analysis.touch.remove')"
                            :aria-label="t('volleyball.analysis.touch.remove')"
                            @click="changeTouch(x, { ignored: true })"
                          >
                            ×
                          </button>
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <p v-else class="muted small">{{ t('volleyball.analysis.noTouches') }}</p>
                <p v-if="hidden.length" class="small muted">
                  {{ t('volleyball.analysis.touch.removed', hidden.length) }}
                  <button class="link" type="button" :disabled="saving" @click="restoreTouches">
                    {{ t('volleyball.analysis.touch.restore') }}
                  </button>
                </p>
              </template>
              <p v-else class="muted">{{ t('volleyball.analysis.pick') }}</p>
            </section>
            <section v-if="show.plan" class="panel plan">
              <LivePlan
                :frame="frame"
                :court="doc.match.court"
                :teams="info.teams"
                :touches="show.arrows ? rallyTouches : []"
                :now="now"
              />
              <small>{{ t('volleyball.analysis.planHelp') }}</small>
            </section>
          </div>
        </template>
      </ReviewLayout>

      <details class="more">
        <summary>{{ t('volleyball.analysis.more') }}</summary>
        <div class="stack big">
          <section class="panel">
            <header>
              <div class="stack tight">
                <h2>{{ t('volleyball.analysis.title') }}</h2>
                <small>{{ t(running ? 'volleyball.analysis.runningHelp' : 'volleyball.analysis.doneHelp') }}</small>
              </div>
              <div class="row">
                <button v-if="running" class="btn danger" type="button" @click="stop">
                  {{ t('volleyball.analysis.stop') }}
                </button>
                <button v-else class="btn ghost sm" type="button" :disabled="busy" @click="start(true)">
                  {{ t('volleyball.analysis.redo') }}
                </button>
              </div>
            </header>
            <JobPanel :job="job" />
          </section>
          <MatchSettings :match="match" :info="info" :players="doc?.players" />
        </div>
      </details>
    </template>

    <MatchSettings v-if="!analysed" :match="match" :info="info" />
  </div>
</template>

<style scoped>
.controls {
  display: grid;
  gap: 8px;
}
.board {
  display: flex;
  align-items: baseline;
  gap: 10px;
  font-weight: 600;
}
.board b {
  font-size: 22px;
  font-variant-numeric: tabular-nums;
}
.toggles {
  gap: 4px 16px;
}
.rows {
  list-style: none;
  margin: 0;
  padding: 0;
  overflow-y: auto;
  min-height: 0;
  display: grid;
  gap: 1px;
  align-content: start;
}
.rows :deep(.off .what) {
  color: var(--dim);
  text-decoration: line-through;
}
.sub {
  display: block;
  font-weight: 400;
}
.none {
  list-style: none;
  padding: 8px;
}
.at {
  font-variant-numeric: tabular-nums;
}
.bad {
  color: var(--danger);
}
.under {
  display: grid;
  gap: 16px;
  align-items: start;
}
.under.split {
  grid-template-columns: minmax(0, 1.5fr) minmax(260px, 1fr);
}
@media (max-width: 1100px) {
  .under.split {
    grid-template-columns: 1fr;
  }
}
.plan {
  padding: 12px;
}
tr.past td {
  color: var(--text);
}
tbody td {
  color: var(--muted);
}
td select {
  min-height: 30px;
  width: auto;
  max-width: 170px;
}
.link {
  background: none;
  border: 0;
  padding: 0;
  font: inherit;
  color: var(--accent);
  cursor: pointer;
  font-variant-numeric: tabular-nums;
}
.more > summary {
  cursor: pointer;
  color: var(--accent);
  font-weight: 600;
  margin-bottom: 12px;
}
</style>
