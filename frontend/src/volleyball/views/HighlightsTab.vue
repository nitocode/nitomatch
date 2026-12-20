<script setup lang="ts">
// The highlights of a match: its best moments ranked (the longest rallies, the aces, the kills, the blocks, the
// saves, the comebacks, the points that decided a set), each played from its first to its last second on the
// video, one after the other if asked; and the way to make a video of them.
import { computed, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import ReviewLayout from '../../components/match/ReviewLayout.vue'
import ReviewRow from '../../components/match/ReviewRow.vue'
import { followLine } from '../../lib/review'
import LivePlan from '../components/LivePlan.vue'
import ResultsGate from '../components/ResultsGate.vue'
import TrackedVideo from '../components/TrackedVideo.vue'
import { ralliesOf, touchesOf, type Highlight, type HighlightKind, type MatchInfo, type ShownFrame } from '../lib/api'
import { clock, playerLabel, said, score, seconds, teamColour } from '../lib/format'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t, te } = useI18n()
const doc = useResults().doc
const ICON: Record<HighlightKind, string> = {
  long_rally: '🔁',
  ace: '🎯',
  kill: '💥',
  block: '🧱',
  save: '🤸',
  comeback: '📈',
  decisive: '🏆',
}
type Order = 'best' | 'time'
const order = ref<Order>('best')
const kind = ref<HighlightKind | ''>('')
const all = computed(() => doc.value?.highlights || [])
const kinds = computed(() => [...new Set(all.value.map((h) => h.kind))])
const shown = computed(() => {
  const list = all.value.filter((h) => !kind.value || h.kind === kind.value)
  return [...list].sort((a, b) => (order.value === 'best' ? b.score - a.score || a.t - b.t : a.t - b.t))
})
const rallies = computed(() => new Map(ralliesOf(doc.value).map((r) => [r.id, r])))
const names = computed(() => Object.fromEntries((doc.value?.players || []).map((p) => [p.id, playerLabel(p)])))
const kindName = (k: string) => (te(`volleyball.highlights.kind.${k}`) ? t(`volleyball.highlights.kind.${k}`) : k)

const player = ref<InstanceType<typeof TrackedVideo> | null>(null)
const now = ref(0)
const frame = shallowRef<ShownFrame | null>(null)
const overlay = ref(false)
const selected = ref<string | null>(null)
const chain = ref(false)
const current = computed(() => shown.value.findIndex((h) => h.id === selected.value))
const picked = computed(() => shown.value[current.value] || null)
const pickedTouches = computed(() =>
  picked.value ? touchesOf(doc.value).filter((x) => x.rally === picked.value?.rally) : [],
)
const list = ref<HTMLElement | null>(null)
followLine(list, current)

function play(h: Highlight, all = false) {
  selected.value = h.id
  chain.value = all
  player.value?.playSpan(h.t, h.end_t)
}
function playAll() {
  if (shown.value.length) play(shown.value[0], true)
}
/** a highlight has played to its end: the next one when they are played in a row */
function ended() {
  if (!chain.value) return
  const next = shown.value[current.value + 1]
  if (next) play(next, true)
  else chain.value = false
}
// a highlight named in the address is shown first
watch(
  [all, () => props.arg],
  () => {
    if (!selected.value && props.arg && all.value.some((h) => h.id === props.arg)) selected.value = props.arg
  },
  { immediate: true },
)
const to = (tab: string, arg?: string) => ({
  name: 'volleyball-match',
  params: { id: props.match, tab, ...(arg ? { arg } : {}) },
})
</script>

<template>
  <ResultsGate :match="match" :info="info">
    <p v-if="!all.length" class="notice">{{ t('volleyball.highlights.none') }}</p>
    <ReviewLayout v-else :side="true">
      <TrackedVideo
        ref="player"
        :match="match"
        :src="info.video.url"
        :size="info.size"
        :teams="info.teams"
        :names="names"
        :tracked="overlay"
        @time="now = $event"
        @frame="frame = $event"
        @span-end="ended"
      />
      <div class="spread">
        <div class="stack tight">
          <template v-if="picked">
            <b>
              <span aria-hidden="true">{{ ICON[picked.kind] || '★' }}</span> {{ said(picked.title) }}
            </b>
            <small>{{ said(picked.why) }}</small>
          </template>
          <small v-else>{{ t('volleyball.highlights.pick') }}</small>
        </div>
        <div class="row">
          <label class="check small">
            <input v-model="overlay" type="checkbox" />{{ t('volleyball.highlights.overlay') }}
          </label>
          <button class="btn sm" type="button" @click="playAll">▶ {{ t('volleyball.highlights.playAll') }}</button>
          <RouterLink class="btn sm primary" :to="to('video', 'highlights')">
            🎬 {{ t('volleyball.highlights.makeVideo') }}
          </RouterLink>
        </div>
      </div>

      <template #side>
        <div class="stack">
          <div class="spread">
            <h2>{{ t('volleyball.highlights.title') }} · {{ shown.length }}</h2>
            <div class="seg sm">
              <button type="button" :class="{ on: order === 'best' }" @click="order = 'best'">
                {{ t('volleyball.highlights.byScore') }}
              </button>
              <button type="button" :class="{ on: order === 'time' }" @click="order = 'time'">
                {{ t('volleyball.highlights.byTime') }}
              </button>
            </div>
          </div>
          <div v-if="kinds.length > 1" class="row kinds">
            <button class="btn sm ghost" type="button" :class="{ active: kind === '' }" @click="kind = ''">
              {{ t('volleyball.highlights.all') }}
            </button>
            <button
              v-for="k in kinds"
              :key="k"
              class="btn sm ghost"
              type="button"
              :class="{ active: kind === k }"
              @click="kind = k"
            >
              {{ ICON[k] || '★' }} {{ kindName(k) }}
            </button>
          </div>
        </div>
        <ul ref="list" class="rows">
          <ReviewRow
            v-for="(h, k) in shown"
            :key="h.id"
            :time="clock(h.t)"
            :colour="teamColour(info.teams, rallies.get(h.rally)?.winner ?? null)"
            :icon="ICON[h.kind] || '★'"
            :now="now >= h.t && now <= h.end_t"
            :strong="selected === h.id"
            @go="play(h)"
          >
            <span v-if="order === 'best'" class="rank">{{ k + 1 }}.</span> {{ said(h.title) }}
            <small class="sub">
              {{ kindName(h.kind) }} · {{ seconds(h.end_t - h.t) }}
              <template v-if="rallies.get(h.rally)?.score_after">
                · {{ score(rallies.get(h.rally)?.score_after) }}
              </template>
            </small>
            <span class="meter" :title="t('volleyball.highlights.score')" aria-hidden="true">
              <i :style="{ width: Math.round(Math.max(0, Math.min(1, h.score)) * 100) + '%' }"></i>
            </span>
          </ReviewRow>
        </ul>
      </template>

      <template v-if="overlay" #below>
        <section class="panel plan">
          <LivePlan
            :frame="frame"
            :court="doc?.match.court ?? null"
            :teams="info.teams"
            :touches="pickedTouches"
            :now="now"
          />
        </section>
      </template>
    </ReviewLayout>
  </ResultsGate>
</template>

<style scoped>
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
.sub {
  display: block;
  font-weight: 400;
}
.rank {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.meter {
  display: block;
  height: 3px;
  margin-top: 4px;
  border-radius: 2px;
  background: var(--line);
  overflow: hidden;
  max-width: 160px;
}
.meter i {
  display: block;
  height: 100%;
  background: var(--accent);
}
.kinds {
  gap: 4px;
}
.plan {
  max-width: 520px;
  padding: 12px;
}
</style>
