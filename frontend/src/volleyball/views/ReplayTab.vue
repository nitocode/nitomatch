<script setup lang="ts">
// A rally replayed in 3D: pick the rally (the longest and the highlights first at hand), the scene is asked to
// the server and played on a volleyball court, with the drawing tools of a coach's board over it.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import RallyReplay from '../components/RallyReplay.vue'
import ResultsGate from '../components/ResultsGate.vue'
import { api, ralliesOf, touchesOf, type MatchInfo, type Rally, type Replay } from '../lib/api'
import { clock, playerName, reasonLabel, score, seconds, teamColour, teamName, teamsOf } from '../lib/format'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t } = useI18n()
const router = useRouter()
const doc = useResults().doc
const teams = computed(() => (doc.value ? teamsOf(doc.value) : props.info.teams))
const rallies = computed(() => ralliesOf(doc.value).filter((r) => !r.ignored))
const starred = computed(() => new Set((doc.value?.highlights || []).map((h) => h.rally)))
/** the rally asked in the address, else the best highlight, else the longest rally */
const wanted = computed<number | null>(() => {
  if (props.arg !== undefined && props.arg !== '' && !Number.isNaN(Number(props.arg))) return Number(props.arg)
  return null
})
const fallback = computed<number | null>(() => {
  const best = [...(doc.value?.highlights || [])].sort((a, b) => b.score - a.score)[0]
  if (best && rallies.value.some((r) => r.id === best.rally)) return best.rally
  const longest = [...rallies.value].sort((a, b) => b.duration_s - a.duration_s)[0]
  return longest ? longest.id : null
})
const picked = computed(() => wanted.value ?? fallback.value)
const rally = computed<Rally | null>(() => rallies.value.find((r) => r.id === picked.value) || null)
const position = computed(() => rallies.value.findIndex((r) => r.id === picked.value))

const replay = ref<Replay | null>(null)
const loading = ref(false)
const error = ref('')
let asked = 0
async function load(id: number | null) {
  const mine = ++asked
  error.value = ''
  if (id == null) {
    replay.value = null
    return
  }
  loading.value = true
  try {
    const found = await api.replay(props.match, id)
    if (mine !== asked) return
    replay.value = found
  } catch (e) {
    if (mine !== asked) return
    replay.value = null
    error.value = (e as Error).message
  } finally {
    if (mine === asked) loading.value = false
  }
}
watch(picked, load, { immediate: true })

const go = (id: number) =>
  router.replace({ name: 'volleyball-match', params: { id: props.match, tab: 'replay', arg: String(id) } })
function neighbour(by: number) {
  const next = rallies.value[position.value + by]
  if (next) go(next.id)
}
const pick = (event: Event) => go(Number((event.target as HTMLSelectElement).value))
const option = (r: Rally) =>
  `${starred.value.has(r.id) ? '★ ' : ''}${t('volleyball.replay.rally', { n: r.id })} · ${clock(r.t)} · ${seconds(r.duration_s, 0)}` +
  (r.winner ? ` · ${score(r.score_after)}` : '')
const camera = computed(() => doc.value?.match.views.find((v) => v.id === rally.value?.view)?.camera ?? null)
const aspect = computed(() => (props.info.size ? props.info.size[0] / props.info.size[1] : undefined))
const touches = computed(() => touchesOf(doc.value).filter((x) => x.rally === picked.value))
</script>

<template>
  <ResultsGate :match="match" :info="info">
    <div class="stack big">
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.replay.title') }}</h2>
            <small>{{ t('volleyball.replay.help') }}</small>
          </div>
        </header>
        <p v-if="!rallies.length" class="notice">{{ t('volleyball.replay.none') }}</p>
        <div v-else class="row">
          <button
            class="btn sm"
            type="button"
            :disabled="position <= 0"
            :title="t('volleyball.replay.previous')"
            :aria-label="t('volleyball.replay.previous')"
            @click="neighbour(-1)"
          >
            ←
          </button>
          <select :value="picked ?? ''" class="pick" :aria-label="t('volleyball.replay.pick')" @change="pick">
            <option v-for="r in rallies" :key="r.id" :value="r.id">{{ option(r) }}</option>
          </select>
          <button
            class="btn sm"
            type="button"
            :disabled="position < 0 || position >= rallies.length - 1"
            :title="t('volleyball.replay.next')"
            :aria-label="t('volleyball.replay.next')"
            @click="neighbour(1)"
          >
            →
          </button>
          <small v-if="rally">
            <template v-if="rally.winner">
              <i class="dot" :style="{ background: teamColour(teams, rally.winner) }"></i>
              {{ teamName(teams, rally.winner) }} · {{ reasonLabel(rally) }}
              <template v-if="rally.by"> · {{ playerName(doc, rally.by) }}</template>
              ·
            </template>
            {{ t('volleyball.analysis.touches', rally.touches) }}
          </small>
        </div>
      </section>

      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-else-if="loading && !replay" class="muted">{{ t('volleyball.replay.loading') }}</p>
      <template v-if="replay">
        <RallyReplay
          :key="match"
          :replay="replay"
          :teams="teams"
          :camera="camera"
          :aspect="aspect"
          :touches="touches"
          :class="{ stale: loading }"
        />
        <p v-if="!replay.players.length || !replay.t.length" class="notice warn">
          {{ t('volleyball.replay.empty') }}
        </p>
        <p class="small muted">{{ t('volleyball.replay.how') }}</p>
      </template>
    </div>
  </ResultsGate>
</template>

<style scoped>
.pick {
  width: auto;
  max-width: min(100%, 420px);
  flex: 1;
}
.stale {
  opacity: 0.6;
}
small .dot {
  margin-right: 4px;
}
</style>
