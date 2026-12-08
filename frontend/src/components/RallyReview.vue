<script setup lang="ts">
// The list beside the HUD video: the rallies in order (click one: the video goes there; the line of the rally
// being played is marked) and, where the analysis is the owner's, a pencil on each to say what really happened,
// plus the names and the score. What is changed waits in the bar (the `bar` slot) to be computed again.
// Three parts, as the layout beside a video expects them: the head, the list, the bar.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import ReviewRow from './match/ReviewRow.vue'
import RallyEditor from './RallyEditor.vue'
import { fmtDuration, type HitOverride, type RallyInfo, type Stats } from '../lib/api'
import { waiting, type Changes, type Draft } from '../lib/corrections'
import { followLine, type ReviewMark } from '../lib/review'
import { badStep, parseScores } from '../lib/score'

const props = defineProps<{
  stats: Stats
  /** what the results already have, and what the draft changes to it */
  saved: Draft
  changed: Changes
  editable?: boolean
  /** the video's time (s) */
  now?: number | null
  /** a rally can be opened in the 3D replay */
  canReplay?: boolean
  busy?: boolean
  /** the list takes the height its column gives it (beside the video), not one of its own (under it) */
  fill?: boolean
}>()
const emit = defineEmits<{ seek: [t: number]; replay: [r: RallyInfo] }>()
const draft = defineModel<Draft>('draft', { required: true })
const { t } = useI18n()

const rallies = computed(() => props.stats.events?.rallies ?? [])
const pane = ref<'rallies' | 'facts'>('rallies')
const editing = ref<string | null>(null)
const colour = (side: number) => props.stats.players.find((p) => p.side === side)?.color
const markOf = (r: RallyInfo): ReviewMark | null => {
  if (!props.editable) return null
  if (waiting(r, props.changed)) return 'pending'
  return r.reason === 'manual' || r.hits.some((h) => h.reviewed) ? 'reviewed' : null
}
// the last rally started at or before the video's time
const current = computed(() => {
  if (props.now === null || props.now === undefined) return -1
  const now = props.now
  let k = -1
  rallies.value.forEach((r, i) => {
    if (r.start_t <= now + 0.2) k = i
  })
  return k
})
const list = ref<HTMLElement | null>(null)
followLine(list, current, () => editing.value !== null)

function save(r: RallyInfo, winner: -1 | 0 | 1 | null, hits: Record<string, HitOverride>) {
  const rally = { ...draft.value.rally }
  if (winner === null) delete rally[r.key]
  else rally[r.key] = winner
  const hit = { ...draft.value.hit }
  for (const [frame, said] of Object.entries(hits)) {
    if (Object.keys(said).length) hit[frame] = said
    else delete hit[frame]
  }
  draft.value = { ...draft.value, rally, hit }
  editing.value = null
}
function undo(r: RallyInfo) {
  const rally = { ...draft.value.rally }
  delete rally[r.key]
  const hit = { ...draft.value.hit }
  for (const h of r.hits) delete hit[String(h.frame)]
  draft.value = { ...draft.value, rally, hit }
  editing.value = null
}

// ---- the names and the score
const text = (e: Event) => (e.target as HTMLInputElement).value
function setTeam(k: number, name: string) {
  const teams = [...draft.value.teams] as [string, string]
  teams[k] = name
  draft.value = { ...draft.value, teams }
}
function setPlayer(k: number, name: string) {
  const players = [...draft.value.players]
  players[k] = name
  draft.value = { ...draft.value, players }
}
function setStart(k: number, value: string) {
  const scoreStart = [...draft.value.scoreStart] as [number, number]
  scoreStart[k] = Math.max(0, Math.round(Number(value) || 0))
  draft.value = { ...draft.value, scoreStart }
}
function setFinal(k: number, value: string) {
  const scoreFinal = [...draft.value.scoreFinal] as [string, string]
  scoreFinal[k] = value
  draft.value = { ...draft.value, scoreFinal }
}
const sequenceError = computed(() => {
  const p = parseScores(draft.value.sequence)
  if (p.error) return t('setup.score.badToken', { tok: p.error })
  const k = badStep(p.scores, draft.value.scoreStart)
  if (k < 0) return ''
  const prev = k ? p.scores[k - 1] : draft.value.scoreStart
  return t('setup.score.badStep', { s: p.scores[k].join('-'), prev: prev.join('-') })
})
const halfFinal = computed(
  () => (String(draft.value.scoreFinal[0]).trim() === '') !== (String(draft.value.scoreFinal[1]).trim() === ''),
)
</script>

<template>
  <div class="rr-head">
    <div v-if="editable" class="seg sm" role="group">
      <button type="button" :class="{ on: pane === 'rallies' }" @click="pane = 'rallies'">
        {{ t('rallies.rallies') }} <span class="n">{{ rallies.length }}</span>
      </button>
      <button type="button" :class="{ on: pane === 'facts' }" @click="pane = 'facts'">
        {{ t('rallies.review.facts')
        }}<span v-if="changed.facts" class="n dot" :title="t('review.mark.pending')">●</span>
      </button>
    </div>
    <h3 v-else>{{ t('rallies.table') }}</h3>
    <small class="muted">
      {{
        pane === 'facts'
          ? t('rallies.review.factsHelp')
          : editable
            ? t('rallies.review.help')
            : t('rallies.review.helpRead')
      }}
    </small>
  </div>

  <ol v-show="pane === 'rallies'" ref="list" class="rr-list" :class="{ fill }">
    <ReviewRow
      v-for="(r, i) in rallies"
      :key="r.key"
      :time="fmtDuration(r.start_t)"
      :colour="r.winner_side >= 0 ? colour(r.winner_side) : undefined"
      :now="i === current"
      :editable="editable"
      :open="editing === r.key"
      :mark="markOf(r)"
      :mark-title="markOf(r) ? t(`review.mark.${markOf(r)}`) : undefined"
      :edit-label="t('review.edit')"
      @go="emit('seek', r.start_t)"
      @edit="editing = editing === r.key ? null : r.key"
    >
      <b class="score">{{ r.score_after[0] }}–{{ r.score_after[1] }}</b>
      {{ r.winner_side >= 0 ? stats.teams[r.winner_side]?.name : t('rallies.review.noPoint') }}
      <small class="muted">· {{ t('rallies.review.nShots', r.shots) }}</small>
      <template v-if="canReplay" #after>
        <button
          type="button"
          class="b3d"
          :title="t('replay.open')"
          :aria-label="t('replay.open')"
          @click="emit('replay', r)"
        >
          3D
        </button>
      </template>
      <template v-if="editing === r.key" #editor>
        <RallyEditor
          :rally="r"
          :stats="stats"
          :draft="draft"
          :saved="saved"
          @save="(winner, hits) => save(r, winner, hits)"
          @cancel="editing = null"
          @undo="undo(r)"
          @seek="emit('seek', $event)"
        />
      </template>
    </ReviewRow>
    <li v-if="!rallies.length" class="muted empty">{{ t('rallies.review.none') }}</li>
  </ol>

  <div v-if="pane === 'facts'" class="rr-facts editor-frame">
    <div class="frame-title">{{ t('rallies.review.names') }}</div>
    <template v-for="team in stats.teams" :key="team.side">
      <label class="field">
        <span>{{ t(team.side === 0 ? 'setup.teamA' : 'setup.teamB') }}</span>
        <input
          type="text"
          maxlength="24"
          :value="draft.teams[team.side]"
          :placeholder="team.name"
          :disabled="busy"
          @input="setTeam(team.side, text($event))"
        />
      </label>
      <label v-for="p in stats.players.filter((x) => x.side === team.side)" :key="p.pid" class="field player">
        <span><i class="pdot" :style="{ background: p.color }"></i>{{ t('setup.playerName', { n: p.pid + 1 }) }}</span>
        <input
          type="text"
          maxlength="24"
          :value="draft.players[p.pid]"
          :placeholder="p.name"
          :disabled="busy"
          @input="setPlayer(p.pid, text($event))"
        />
      </label>
    </template>

    <div class="frame-title">{{ t('rallies.score') }}</div>
    <div class="field">
      <span>{{ t('rallies.review.scoreStart') }}</span>
      <div class="pair">
        <input
          v-for="k in [0, 1]"
          :key="k"
          type="number"
          min="0"
          max="30"
          :value="draft.scoreStart[k]"
          :disabled="busy"
          :aria-label="stats.teams[k]?.name"
          @input="setStart(k, text($event))"
        />
      </div>
    </div>
    <div class="field">
      <span>{{ t('rallies.review.scoreFinal') }}</span>
      <div class="pair">
        <input
          v-for="k in [0, 1]"
          :key="k"
          type="number"
          min="0"
          max="30"
          placeholder="?"
          :value="draft.scoreFinal[k]"
          :disabled="busy"
          :aria-label="stats.teams[k]?.name"
          @input="setFinal(k, text($event))"
        />
      </div>
    </div>
    <small v-if="halfFinal" class="warn">{{ t('rallies.review.halfFinal') }}</small>
    <label class="sequence">
      <span>{{ t('setup.score.sequence') }}</span>
      <textarea
        rows="4"
        spellcheck="false"
        :value="draft.sequence"
        :placeholder="t('setup.score.placeholder')"
        :disabled="busy"
        @input="draft = { ...draft, sequence: text($event) }"
      ></textarea>
    </label>
    <small v-if="sequenceError" class="warn">{{ sequenceError }}</small>
    <small class="muted">{{ t('setup.score.help') }}</small>
  </div>

  <slot name="bar" />
</template>

<style scoped>
.rr-head {
  display: grid;
  gap: 6px;
  min-width: 0;
}
.rr-head h3 {
  margin: 0;
}
.rr-head .seg {
  justify-self: start;
  max-width: 100%;
}
.n {
  opacity: 0.7;
  font-weight: 500;
  margin-left: 4px;
}
.n.dot {
  color: var(--orange);
  opacity: 1;
  font-size: 9px;
  vertical-align: middle;
}
.seg button.on .n.dot {
  color: #04121c;
}
.rr-list {
  list-style: none;
  margin: 0;
  padding: 0;
  overflow-y: auto;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 2px;
  align-content: start;
  min-height: 0;
}
/* under the video (a phone): a list of its own height, the page scrolls past it */
.rr-list:not(.fill) {
  max-height: 70vh;
}
.score {
  font-variant-numeric: tabular-nums;
  margin-right: 6px;
}
.b3d {
  flex: none;
  width: 34px;
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  color: var(--accent);
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
}
.b3d:hover {
  background: rgba(79, 216, 255, 0.1);
}
.empty {
  padding: 8px;
}
.rr-facts {
  overflow-y: auto;
  min-height: 0;
  align-content: start;
}
.rr-facts .frame-title:not(:first-child) {
  margin-top: 6px;
}
.player > span {
  display: flex;
  align-items: center;
  gap: 6px;
}
.pdot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  flex: none;
}
.pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 72px));
  gap: 8px;
}
.sequence {
  display: grid;
  gap: 4px;
  font-size: 14px;
}
.sequence > span {
  color: var(--muted);
}
.sequence textarea {
  width: 100%;
  padding: 8px;
  font: inherit;
  font-size: 14px;
  color: var(--text);
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: 8px;
  resize: vertical;
}
.warn {
  color: var(--orange);
}
</style>
