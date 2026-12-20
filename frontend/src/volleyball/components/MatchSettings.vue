<script setup lang="ts">
// What was said of a match, changed without reading the video again: its name and date, the teams, the court and
// its net, the level, and the players' names and shirt numbers once the analysis has found them.
import { computed, inject, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, TEAMS, type MatchInfo, type PlayerResult } from '../lib/api'
import { formOf, netOk, said } from '../lib/form'
import { teamColour, teamName } from '../lib/format'
import MatchFields from './MatchFields.vue'

const props = defineProps<{ match: string; info: MatchInfo; players?: PlayerResult[] }>()
const { t } = useI18n()
const reload = inject<() => Promise<void>>('reload', async () => {})
const error = ref('')
const saving = ref(false)
const saved = ref(false)

const form = ref(formOf(props.info))
type Named = Record<string, { name: string; number: number | '' }>
const named = ref<Named>({})
const fill = () => {
  form.value = formOf(props.info)
  const out: Named = {}
  for (const p of props.players || []) {
    const own = props.info.players?.[p.id]
    out[p.id] = { name: own?.name ?? p.name ?? '', number: own?.number ?? p.number ?? '' }
  }
  named.value = out
}
// filled again for another match or other players, not each time the page hears of the same match again
watch(() => `${props.info.id}|${(props.players || []).map((p) => p.id).join()}`, fill, { immediate: true })

const roster = computed(() =>
  TEAMS.map((team) => ({ team, players: (props.players || []).filter((p) => p.team === team) })).filter(
    (g) => g.players.length,
  ),
)
const playersSaid = () => {
  const out: MatchInfo['players'] = {}
  for (const [id, p] of Object.entries(named.value)) {
    const name = p.name.trim()
    if (name || p.number !== '') out[id] = { name: name || null, number: p.number === '' ? null : Number(p.number) }
  }
  return out
}
/** the names given, written the same way whatever their order (to tell whether something changed) */
const written = (players: MatchInfo['players']) =>
  JSON.stringify(
    Object.keys(players)
      .sort()
      .map((id) => [id, players[id].name || null, players[id].number ?? null])
      .filter(([, name, number]) => name != null || number != null),
  )
const changed = computed(
  () =>
    JSON.stringify(said(form.value)) !== JSON.stringify(said(formOf(props.info))) ||
    written(playersSaid()) !== written(props.info.players || {}),
)
const courtChanged = computed(() => {
  const now = said(form.value).court
  return now.kind !== props.info.court.kind || now.net !== props.info.court.net
})

async function save() {
  if (
    courtChanged.value &&
    form.value.kind !== props.info.court.kind &&
    props.info.views.some((v) => v.marked) &&
    !confirm(t('volleyball.settings.confirmCourt'))
  )
    return
  saving.value = true
  error.value = ''
  saved.value = false
  try {
    await api.update(props.match, { ...said(form.value), players: playersSaid() })
    await reload()
    fill()
    saved.value = true
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack tight">
        <h2>{{ t('volleyball.settings.title') }}</h2>
        <small>{{ t('volleyball.settings.help') }}</small>
      </div>
    </header>
    <div class="two">
      <label class="field">
        {{ t('volleyball.form.name') }}
        <input v-model="form.name" maxlength="80" />
      </label>
      <label class="field">
        {{ t('volleyball.form.date') }}
        <input v-model="form.date" type="date" />
      </label>
    </div>
    <MatchFields v-model="form" />

    <template v-if="roster.length">
      <div class="stack tight">
        <h3>{{ t('volleyball.settings.players') }}</h3>
        <small>{{ t('volleyball.settings.playersHelp') }}</small>
      </div>
      <div class="two">
        <fieldset v-for="group in roster" :key="group.team">
          <legend>
            <i class="dot" :style="{ background: teamColour(info.teams, group.team) }"></i>
            {{ teamName(info.teams, group.team) }}
          </legend>
          <div v-for="p in group.players" :key="p.id" class="player">
            <span class="id">{{ p.id }}<small v-if="p.role === 'libero'"> · L</small></span>
            <input
              v-model="named[p.id].name"
              maxlength="40"
              :placeholder="t('volleyball.settings.playerName')"
              :aria-label="t('volleyball.settings.playerName')"
            />
            <input
              v-model.number="named[p.id].number"
              type="number"
              min="0"
              max="99"
              placeholder="#"
              :aria-label="t('volleyball.settings.playerNumber')"
            />
          </div>
        </fieldset>
      </div>
    </template>

    <p v-if="error" class="error-box">{{ error }}</p>
    <div class="row">
      <button
        class="btn primary"
        :disabled="!changed || saving || !form.name.trim() || !netOk(form)"
        type="button"
        @click="save"
      >
        {{ saving ? t('volleyball.saving') : t('volleyball.save') }}
      </button>
      <small v-if="saved && !changed" class="ok">✓ {{ t('volleyball.saved') }}</small>
      <small>{{ t('volleyball.settings.video', { name: info.video.name }) }}</small>
    </div>
  </section>
</template>

<style scoped>
legend {
  display: flex;
  align-items: center;
  gap: 8px;
}
.player {
  display: grid;
  grid-template-columns: 44px minmax(0, 1fr) 72px;
  gap: 8px;
  align-items: center;
}
.id {
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.ok {
  color: var(--accent-2);
  font-weight: 600;
}
</style>
