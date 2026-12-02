<script setup lang="ts">
// The actions of the match, in order, with a filter per kind. Click one: the video at that moment (to check it).
import { computed, nextTick, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { MatchEvent } from '../lib/api'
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
  }>(),
  { now: null, initial: 'key', height: '420px', fill: false },
)
const emit = defineEmits<{ seek: [t: number] }>()
const { t } = useI18n()

const KINDS = [
  { id: 'key', types: ['goal', 'shot', 'save'] },
  { id: 'goal', types: ['goal'] },
  { id: 'pass', types: ['pass'] },
  { id: 'interception', types: ['interception'] },
  { id: 'save', types: ['save'] },
  { id: 'all', types: ['goal', 'shot', 'save', 'pass', 'interception'] },
]
const kind = ref(props.initial)
/** a team id, or 'all' */
const team = ref('all')
/** a player id: their actions, the passes they received, the goals they set up */
const player = ref('')
const types = computed(() => (KINDS.find((k) => k.id === kind.value) ?? KINDS[0]).types)
const people = computed(() =>
  [...new Set(props.events.flatMap((e) => [e.player, e.to, e.assist]).filter((id): id is string => !!id))].sort((a, b) =>
    props.label(a).localeCompare(props.label(b)),
  ),
)
const mine = computed(() =>
  props.events.filter(
    (e) => (team.value === 'all' || e.team === team.value) && (!player.value || [e.player, e.to, e.assist].includes(player.value)),
  ),
)
const shown = computed(() => mine.value.filter((e) => types.value.includes(e.type)))
const count = (k: { types: string[] }) => mine.value.filter((e) => k.types.includes(e.type)).length
const colour = (id: string | null | undefined) => theme.value.series[props.teams.findIndex((x) => x.id === id)] || theme.value.muted
const ICON: Record<string, string> = { goal: '⚽', shot: '🎯', save: '🧤', interception: '✋', pass: '→' }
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
// the action going on stays in sight while the video plays, unless the list is being browsed (the pointer on it)
const list = ref<HTMLElement | null>(null)
watch(current, async (k) => {
  await nextTick()
  const view = list.value
  const row = view?.children[k] as HTMLElement | undefined
  if (!view || !row || view.matches(':hover')) return
  const top = row.getBoundingClientRect().top - view.getBoundingClientRect().top + view.scrollTop
  if (top < view.scrollTop || top + row.offsetHeight > view.scrollTop + view.clientHeight) {
    view.scrollTop = Math.max(0, top - view.clientHeight / 3)
  }
})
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
      <button v-for="k in KINDS" :key="k.id" class="btn sm" :class="{ primary: kind === k.id }" @click="kind = k.id">
        {{ t(`football.actions.kinds.${k.id}`) }} <span class="n">{{ count(k) }}</span>
      </button>
    </div>
    <ol ref="list" class="list" :style="fill ? undefined : { maxHeight: height }">
      <li v-for="(e, i) in shown" :key="`${e.t}-${e.type}-${i}`" :class="{ goal: e.type === 'goal', now: i === current }">
        <button class="line" @click="emit('seek', e.t)">
          <span class="time">{{ clock(e.t) }}</span>
          <i class="dot" :style="{ background: colour(e.team) }"></i>
          <span class="icon" aria-hidden="true">{{ ICON[e.type] }}</span>
          <span class="what">{{ text(e) }}</span>
          <span class="go" aria-hidden="true">▶</span>
        </button>
      </li>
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
.line {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 10px;
  font: inherit;
  font-weight: 500;
  color: var(--text);
  background: transparent;
  border: 0;
  border-radius: var(--radius);
  padding: 6px 8px;
  min-height: 34px;
  cursor: pointer;
}
.line:hover {
  background: rgba(79, 216, 255, 0.06);
}
.time {
  font-variant-numeric: tabular-nums;
  color: var(--muted);
  width: 40px;
  flex: none;
  text-align: left;
}
.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex: none;
}
.icon {
  width: 18px;
  text-align: center;
  flex: none;
}
.what {
  flex: 1;
  text-align: left;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.go {
  color: var(--accent);
  font-size: 11px;
  opacity: 0;
}
.line:hover .go {
  opacity: 1;
}
li.goal .what {
  font-weight: 700;
}
li.now .line {
  background: var(--panel-2);
  box-shadow: inset 2px 0 0 var(--accent);
}
.empty {
  padding: 8px;
}
</style>
