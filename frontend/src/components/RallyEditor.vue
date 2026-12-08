<script setup lang="ts">
// What the owner saw of a rally, which wins over the analysis: who won the point, and for each shot its name and
// who played it. Saving keeps it in the draft (the bar under the list computes the results again).
import { computed, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import EditorFrame from './match/EditorFrame.vue'
import { fmtDuration, type HitInfo, type HitOverride, type RallyInfo, type Shot, type Stats } from '../lib/api'
import { SHOT_NAMES, tidy, type Draft } from '../lib/corrections'

const props = defineProps<{
  rally: RallyInfo
  stats: Stats
  /** what is on screen, and what the results already have */
  draft: Draft
  saved: Draft
}>()
const emit = defineEmits<{
  /** the winner said (null: what the detection says) and, for every shot of the rally, what is said of it */
  save: [winner: -1 | 0 | 1 | null, hits: Record<string, HitOverride>]
  cancel: []
  undo: []
  seek: [t: number]
}>()
const { t } = useI18n()

const key = (h: HitInfo) => String(h.frame)
const winner = ref<'' | -1 | 0 | 1>(props.draft.rally[props.rally.key] ?? '')
const who = reactive<Record<string, number>>({})
const shot = reactive<Record<string, Shot>>({})
for (const h of props.rally.hits) {
  who[key(h)] = props.draft.hit[key(h)]?.pid ?? h.pid
  shot[key(h)] = props.draft.hit[key(h)]?.shot ?? h.shot
}
// what the detection says of the point: known under a correction since the analysis keeps it
const auto = computed(() => {
  const side =
    props.rally.auto_winner_side ?? (props.saved.rally[props.rally.key] === undefined ? props.rally.winner_side : null)
  if (side === null || side === undefined) return ''
  return side >= 0 ? (props.stats.teams[side]?.name ?? '') : t('rallies.review.noPoint')
})
const shotsOf = (h: HitInfo): Shot[] => (SHOT_NAMES.includes(h.shot) ? SHOT_NAMES : [h.shot, ...SHOT_NAMES])
const corrected = computed(
  () => props.rally.key in props.draft.rally || props.rally.hits.some((h) => key(h) in props.draft.hit),
)

function save() {
  const hits: Record<string, HitOverride> = {}
  for (const h of props.rally.hits) {
    // a shot left as it shows keeps what the results already have of it (a correction made before, or nothing)
    const before = tidy(props.saved.hit[key(h)])
    hits[key(h)] = tidy({
      shot: shot[key(h)] !== h.shot ? shot[key(h)] : before.shot,
      pid: who[key(h)] !== h.pid ? who[key(h)] : before.pid,
    })
  }
  emit('save', winner.value === '' ? null : winner.value, hits)
}
</script>

<template>
  <EditorFrame
    :title="
      t('rallies.review.rally', { n: rally.index + 1, from: fmtDuration(rally.start_t), to: fmtDuration(rally.end_t) })
    "
    :undo="corrected"
    @save="save"
    @cancel="emit('cancel')"
    @undo="emit('undo')"
  >
    <div class="field">
      <span>{{ t('rallies.col.winner') }}</span>
      <div class="seg sm" role="group" :aria-label="t('rallies.col.winner')">
        <button type="button" :class="{ on: winner === '' }" :title="t('rallies.review.autoHelp')" @click="winner = ''">
          {{ t('rallies.auto') }}<template v-if="auto"> · {{ auto }}</template>
        </button>
        <button
          v-for="team in stats.teams"
          :key="team.side"
          type="button"
          :class="{ on: winner === team.side }"
          @click="winner = team.side as 0 | 1"
        >
          {{ team.name }}
        </button>
        <button type="button" :class="{ on: winner === -1 }" @click="winner = -1">
          {{ t('rallies.review.noPoint') }}
        </button>
      </div>
    </div>
    <template v-if="rally.hits.length">
      <div class="hits-title">
        {{ t('rallies.col.sequence') }} <small class="muted">· {{ t('rallies.review.hitsHelp') }}</small>
      </div>
      <ol class="hits">
        <li v-for="h in rally.hits" :key="h.frame" :class="{ inferred: h.inferred }">
          <button type="button" class="at" :title="t('rallies.play')" @click="emit('seek', h.t)">
            {{ fmtDuration(h.t) }}
          </button>
          <select v-model.number="who[key(h)]" :aria-label="t('rallies.review.player')">
            <option v-for="p in stats.players" :key="p.pid" :value="p.pid">{{ p.name }}</option>
          </select>
          <select v-model="shot[key(h)]" :aria-label="t('rallies.review.shot')">
            <option v-for="s in shotsOf(h)" :key="s" :value="s">{{ t('shot.' + s) }}</option>
          </select>
        </li>
      </ol>
    </template>
  </EditorFrame>
</template>

<style scoped>
.hits-title {
  font-size: 13px;
  font-weight: 600;
}
.hits {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 4px;
}
.hits li {
  display: grid;
  grid-template-columns: 44px minmax(0, 1fr) minmax(0, 1.25fr);
  gap: 6px;
  align-items: center;
}
.at {
  border: 0;
  background: transparent;
  color: var(--accent);
  font: inherit;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
  text-align: left;
  padding: 0;
  cursor: pointer;
}
.at:hover {
  text-decoration: underline;
}
.inferred .at {
  opacity: 0.6;
}
</style>
