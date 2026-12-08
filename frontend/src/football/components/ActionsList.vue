<script setup lang="ts">
// The actions of the match, in order, with a filter per kind. Click one: the video at that moment (to check it).
// With `editable` (the Video tab), a pencil on each line opens what the `editor` slot holds under it: what the
// owner saw there, which wins over the analysis.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import ReviewRow from '../../components/match/ReviewRow.vue'
import { followLine, type ReviewMark } from '../../lib/review'
import type { MatchEvent } from '../lib/api'
import { ICON } from '../lib/corrections'
import { clock } from '../lib/format'
import { theme } from '../lib/theme'

const props = withDefaults(
  defineProps<{
    /** match.json events */
    events: MatchEvent[]
    teams: { id: string; name: string | null }[]
    /** player id -> short name */
    label: (id: string) => string
    /** the video's time: the action going on is marked */
    now?: number | null
    initial?: string
    height?: string
    /** the list takes the height its parent gives it (a column next to the video), not `height` */
    fill?: boolean
    /** each action can be corrected */
    editable?: boolean
    /** the action whose editor is open */
    open?: MatchEvent | null
    /** what the owner's corrections say of an action (waiting to be computed, impossible to apply) */
    mark?: (e: MatchEvent) => ReviewMark | null
  }>(),
  { now: null, initial: 'key', height: '420px', fill: false, editable: false, open: null, mark: undefined },
)
const emit = defineEmits<{ seek: [t: number]; edit: [e: MatchEvent] }>()
defineSlots<{ editor?(props: { event: MatchEvent }): unknown }>()
const { t } = useI18n()

const ALL = ['goal', 'shot', 'save', 'pass', 'interception']
// what happens in front of goal first, then with the ball: the short names together fill a line of the column
const KINDS = [
  { id: 'key', types: ['goal', 'shot', 'save'] },
  { id: 'goal', types: ['goal'] },
  { id: 'save', types: ['save'] },
  { id: 'pass', types: ['pass'] },
  { id: 'interception', types: ['interception'] },
  { id: 'all', types: ALL },
  // what the owner corrected: only where actions can be corrected
  { id: 'reviewed', types: ALL, reviewed: true },
]
const kinds = computed(() =>
  KINDS.filter((k) => !k.reviewed || (props.editable && props.events.some((e) => e.reviewed))),
)
const kind = ref(props.initial)
/** a team id, or 'all' */
const team = ref('all')
/** a player id: their actions, the passes they received, the goals they set up */
const player = ref('')
const chosen = computed(() => kinds.value.find((k) => k.id === kind.value) ?? KINDS[0])
const people = computed(() =>
  [...new Set(props.events.flatMap((e) => [e.player, e.to, e.assist]).filter((id): id is string => !!id))].sort(
    (a, b) => props.label(a).localeCompare(props.label(b)),
  ),
)
const mine = computed(() =>
  props.events.filter(
    (e) =>
      (team.value === 'all' || e.team === team.value) &&
      (!player.value || [e.player, e.to, e.assist].includes(player.value)),
  ),
)
const fits = (k: (typeof KINDS)[number], e: MatchEvent) => k.types.includes(e.type) && (!k.reviewed || !!e.reviewed)
// the action being corrected stays in the list, whatever the filter
const shown = computed(() => mine.value.filter((e) => fits(chosen.value, e) || e === props.open))
const count = (k: (typeof KINDS)[number]) => mine.value.filter((e) => fits(k, e)).length
const colour = (id: string | null | undefined) =>
  theme.value.series[props.teams.findIndex((x) => x.id === id)] || theme.value.muted
const who = (id: string | undefined) => (id ? props.label(id) : t('football.actionText.someone'))
function text(e: MatchEvent): string {
  switch (e.type) {
    case 'goal':
      return (
        t(e.own_goal ? 'football.actionText.ownGoal' : 'football.actionText.goal', { who: who(e.player) }) +
        (e.assist ? t('football.actionText.assist', { who: who(e.assist) }) : '')
      )
    case 'shot':
      return t(e.on_target ? 'football.actionText.shotOn' : 'football.actionText.shotOff', { who: who(e.player) })
    case 'save':
      return t('football.actionText.save', { who: who(e.player) })
    case 'interception':
      return t('football.actionText.interception', { who: who(e.player) })
    default:
      return e.success
        ? t('football.actionText.pass', { from: who(e.player), to: who(e.to) })
        : t('football.actionText.passMissed', { who: who(e.player) })
  }
}
const markOf = (e: MatchEvent): ReviewMark | null =>
  props.mark?.(e) ?? (props.editable && e.reviewed ? 'reviewed' : null)
// the last action started at or before the video's time
const current = computed(() => {
  if (props.now == null) return -1
  const now = props.now
  let k = -1
  shown.value.forEach((e, i) => {
    if (e.t <= now + 0.2) k = i
  })
  return k
})
// the action going on stays in sight while the video plays, unless the list is being browsed or an action corrected
const list = ref<HTMLElement | null>(null)
followLine(list, current, () => !!props.open)
</script>

<template>
  <div class="actions" :class="{ fill }">
    <div class="row filters">
      <div class="seg sm" role="group" :aria-label="t('football.team')">
        <button :class="{ on: team === 'all' }" @click="team = 'all'">{{ t('football.all') }}</button>
        <button v-for="x in teams" :key="x.id" :class="{ on: team === x.id }" @click="team = x.id">{{ x.name }}</button>
      </div>
      <select v-model="player" class="pick" :aria-label="t('football.player')">
        <option value="">{{ t('football.actions.everyone') }}</option>
        <option v-for="id in people" :key="id" :value="id">{{ label(id) }}</option>
      </select>
    </div>
    <div class="row kinds" role="group" :aria-label="t('football.actions.kind')">
      <button v-for="k in kinds" :key="k.id" class="btn sm" :class="{ primary: kind === k.id }" @click="kind = k.id">
        {{ t(`football.actions.kinds.${k.id}`) }} <span class="n">{{ count(k) }}</span>
      </button>
    </div>
    <ol ref="list" class="list" :style="fill ? undefined : { maxHeight: height }">
      <ReviewRow
        v-for="(e, i) in shown"
        :key="`${e.t}-${e.type}-${i}`"
        :time="clock(e.t)"
        :colour="colour(e.team)"
        :icon="ICON[e.type]"
        :now="i === current"
        :strong="e.type === 'goal'"
        :editable="editable"
        :open="e === open"
        :mark="markOf(e)"
        :mark-title="markOf(e) ? t(`review.mark.${markOf(e)}`) : undefined"
        :edit-label="t('review.edit')"
        @go="emit('seek', e.t)"
        @edit="emit('edit', e)"
      >
        {{ text(e) }}
        <template v-if="e === open" #editor><slot name="editor" :event="e" /></template>
      </ReviewRow>
      <li v-if="!shown.length" class="muted empty">{{ t('football.actions.none') }}</li>
    </ol>
  </div>
</template>

<style scoped>
/* in a panel on a phone: no wider than the panel, whatever the longest line */
.actions {
  min-width: 0;
}
.filters {
  margin-bottom: 8px;
}
.pick {
  width: auto;
  min-height: 30px;
  padding: 0 8px;
  font-size: 14px;
}
.kinds {
  gap: 6px;
}
.n {
  opacity: 0.7;
  font-weight: 500;
}
.list {
  list-style: none;
  margin: 8px 0 0;
  padding: 0;
  overflow-y: auto;
  display: grid;
  /* one column no wider than the list: a long action is cut with an ellipsis, the list never scrolls sideways */
  grid-template-columns: minmax(0, 1fr);
  gap: 2px;
  align-content: start;
}
.actions.fill {
  display: flex;
  flex-direction: column;
  min-height: 0;
  height: 100%;
}
.actions.fill .list {
  flex: 1;
  min-height: 0;
}
/* in a column beside the video the kinds go on as many lines as they need (a line that scrolls sideways cannot be
   moved with a mouse), and they are smaller there: the list keeps the height */
.actions.fill .kinds {
  flex: none;
  gap: 5px;
}
.actions.fill .kinds .btn {
  min-height: 26px;
  padding: 0 8px;
}
.actions.fill .filters {
  flex: none;
}
.empty {
  padding: 8px;
}
</style>
