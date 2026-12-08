<script setup lang="ts">
// What really happened: the form under an action of the list (who scored, on target or not, stopped by whom, a
// pass and not a shot, not an action at all), or for an action the analysis did not find, added at the video's
// time. Saving computes nothing: the corrections wait in the bar under the list.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import EditorFrame from '../../components/match/EditorFrame.vue'
import type { MatchEvent } from '../lib/api'
import { ACTION_KINDS, type ActionKind, type Correction } from '../lib/corrections'
import { clock } from '../lib/format'

interface Person {
  id: string
  name: string | null
  team: string | null
}

const props = defineProps<{
  /** the action to correct; null: one to add at `t` */
  event: MatchEvent | null
  /** the video's time (match seconds), for an action to add */
  t: number
  players: Person[]
  teams: { id: string; name: string | null }[]
  /** every action, to find the save that goes with a shot */
  events: MatchEvent[]
  /** corrections already are about this action: they can be taken back */
  corrected?: boolean
  saving?: boolean
}>()
const emit = defineEmits<{ save: [corrections: Correction[]]; cancel: []; undo: [] }>()
const { t } = useI18n()

const NOBODY = '-'
const e = props.event
const named = computed(() =>
  props.players.filter((p) => p.name).sort((a, b) => (a.name as string).localeCompare(b.name as string)),
)
const nameOf = (id: string | undefined | null) => props.players.find((p) => p.id === id)?.name || ''
const teamOf = (name: string) => named.value.find((p) => p.name === name)?.team ?? null
const byTeam = computed(() =>
  props.teams.map((team) => ({ team, players: named.value.filter((p) => p.team === team.id) })),
)
/** the save found right after a shot, by the other team */
const savedAfter = (shot: MatchEvent) =>
  props.events.find((s) => s.type === 'save' && s.team !== shot.team && s.t - shot.t >= -0.5 && s.t - shot.t <= 3)

const kind = ref<ActionKind>(e && (ACTION_KINDS as string[]).includes(e.type) ? (e.type as ActionKind) : 'goal')
/** the shot of the list said to be a pass */
const wasPass = ref(false)
const shown = computed<ActionKind>(() => (wasPass.value ? 'pass' : kind.value))
/** a name; '' = whoever the analysis found */
const who = ref(nameOf(e?.player))
/** a name, '' (as found) or NOBODY */
const assist = ref(nameOf(e?.assist))
const onTarget = ref(e ? !!e.on_target : true)
const stop = e && e.type === 'shot' ? savedAfter(e) : undefined
const saved = ref(!!stop)
/** a name; '' = the goalkeeper of the moment */
const keeper = ref(nameOf(stop?.player))
/** a name; '' = nobody (a pass that failed) */
const to = ref(nameOf(e?.to))
const team = ref(e?.team || props.teams[0]?.id || '')

const at = computed(() => (e ? e.t : Math.round(props.t * 10) / 10))
// the team whose players can have given the ball, or stopped the shot
const scoringTeam = computed(() => (who.value ? teamOf(who.value) : e ? (e.team ?? null) : team.value))
const mates = computed(() => named.value.filter((p) => p.team === scoringTeam.value && p.name !== who.value))
const opponents = computed(() => named.value.filter((p) => p.team !== scoringTeam.value))
const needsWho = computed(() => shown.value === 'pass' || (!e && shown.value !== 'goal'))
const canSave = computed(
  () => (!needsWho.value || !!who.value) && (named.value.length > 0 || (!e && shown.value === 'goal')),
)

function build(): Correction {
  const base: Correction = { t: at.value, kind: shown.value, player: who.value || null }
  if (!e) base.new = true
  if (shown.value === 'goal') {
    base.assist = assist.value && assist.value !== NOBODY ? assist.value : null
    base.no_assist = assist.value === NOBODY
    if (!e && !who.value) base.team = team.value
  } else if (shown.value === 'shot') {
    const stopped = onTarget.value && saved.value
    base.on_target = onTarget.value
    base.saved_by = stopped && keeper.value ? keeper.value : null
    base.saved = onTarget.value ? (stopped ? (keeper.value ? null : true) : false) : null
  } else if (shown.value === 'pass') {
    base.to = to.value || null
  }
  return base
}
const save = () => emit('save', [build()])
const notOne = () => e && emit('save', [{ t: e.t, kind: 'none', what: e.type }])
</script>

<template>
  <EditorFrame
    :title="e ? undefined : t('football.fix.addAt', { time: clock(at) })"
    :saving="saving"
    :can-save="canSave"
    :undo="corrected"
    @save="save"
    @cancel="emit('cancel')"
    @undo="emit('undo')"
  >
    <p v-if="!named.length" class="notice warn small">{{ t('football.fix.needNames') }}</p>

    <div v-if="!e" class="seg sm" role="group" :aria-label="t('football.actions.kind')">
      <button v-for="k in ACTION_KINDS" :key="k" type="button" :class="{ on: kind === k }" @click="kind = k">
        {{ t(`football.fix.kind.${k}`) }}
      </button>
    </div>

    <label class="field">
      <span>{{ t(`football.fix.who.${shown}`) }}</span>
      <select v-model="who">
        <option value="">
          {{ needsWho ? t('football.fix.choose') : e ? t('football.fix.asFound') : t('football.fix.unknown') }}
        </option>
        <optgroup v-for="g in byTeam" :key="g.team.id" :label="g.team.name || g.team.id">
          <option v-for="p in g.players" :key="p.id" :value="p.name">{{ p.name }}</option>
        </optgroup>
      </select>
    </label>

    <template v-if="shown === 'goal'">
      <div v-if="!e && !who" class="field">
        <span>{{ t('football.team') }}</span>
        <div class="seg sm" role="group">
          <button v-for="x in teams" :key="x.id" type="button" :class="{ on: team === x.id }" @click="team = x.id">
            {{ x.name || x.id }}
          </button>
        </div>
      </div>
      <label class="field">
        <span>{{ t('football.fix.assist') }}</span>
        <select v-model="assist">
          <option value="">{{ e ? t('football.fix.asFound') : t('football.fix.unknown') }}</option>
          <option :value="NOBODY">{{ t('football.fix.nobody') }}</option>
          <option v-for="p in mates" :key="p.id" :value="p.name">{{ p.name }}</option>
        </select>
      </label>
    </template>

    <template v-else-if="shown === 'shot'">
      <div class="field">
        <span>{{ t('football.fix.onTarget') }}</span>
        <div class="seg sm" role="group">
          <button type="button" :class="{ on: onTarget }" @click="onTarget = true">{{ t('football.fix.yes') }}</button>
          <button type="button" :class="{ on: !onTarget }" @click="onTarget = false">{{ t('football.fix.no') }}</button>
        </div>
      </div>
      <!-- kept in the page when the shot is off target: the buttons under it do not move -->
      <div class="field" :class="{ off: !onTarget }">
        <span>{{ t('football.fix.saved') }}</span>
        <div class="seg sm" role="group">
          <button type="button" :disabled="!onTarget" :class="{ on: onTarget && saved }" @click="saved = true">
            {{ t('football.fix.yes') }}
          </button>
          <button type="button" :disabled="!onTarget" :class="{ on: onTarget && !saved }" @click="saved = false">
            {{ t('football.fix.no') }}
          </button>
        </div>
      </div>
      <label class="field" :class="{ off: !onTarget || !saved }">
        <span>{{ t('football.fix.by') }}</span>
        <select v-model="keeper" :disabled="!onTarget || !saved">
          <option value="">{{ t('football.fix.keeperOfMoment') }}</option>
          <option v-for="p in opponents" :key="p.id" :value="p.name">{{ p.name }}</option>
        </select>
      </label>
    </template>

    <label v-else-if="shown === 'pass'" class="field">
      <span>{{ t('football.fix.to') }}</span>
      <select v-model="to">
        <option value="">{{ t('football.fix.toNobody') }}</option>
        <optgroup v-for="g in byTeam" :key="g.team.id" :label="g.team.name || g.team.id">
          <option v-for="p in g.players.filter((x) => x.name !== who)" :key="p.id" :value="p.name">{{ p.name }}</option>
        </optgroup>
      </select>
    </label>

    <template v-if="e" #more>
      <button
        v-if="e.type === 'shot'"
        type="button"
        class="btn sm"
        :class="{ primary: wasPass }"
        :aria-pressed="wasPass"
        @click="wasPass = !wasPass"
      >
        {{ t('football.fix.wasPass') }}
      </button>
      <button type="button" class="btn sm ghost danger" :disabled="saving" @click="notOne">
        ✕ {{ t(`football.fix.not.${e.type}`) }}
      </button>
    </template>
  </EditorFrame>
</template>

<style scoped>
.field.off {
  opacity: 0.4;
}
.notice {
  margin: 0;
}
</style>
