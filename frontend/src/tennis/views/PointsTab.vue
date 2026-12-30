<script setup lang="ts">
// The video (with the HUD once drawn) and every point found: the score before it, who served, who won and how, its
// shots. A click plays the point; the owner corrects a winner or removes what is not a point, and the score that
// follows is computed again.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { KINDS, racketApi, clock, type Job, type Match, type MatchPoint, type Settings, type Side } from '../lib/api'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const api = racketApi(padel)

const props = defineProps<{ id: string; job: Job; match: Match; version: number }>()
const emit = defineEmits<{ correct: [changes: Partial<Settings>] }>()
const { t, locale } = useI18n()
const video = ref<HTMLVideoElement | null>(null)
const now = ref(0)
const src = computed(() => (props.job.has_output ? api.videoUrl(props.id, props.version) : api.analysedUrl(props.id)))
const names = computed(() => props.match.names)
const current = computed(() => {
  const ps = props.match.points
  let c = -1
  for (let i = 0; i < ps.length; i++) if (ps[i].t0 - 0.3 <= now.value) c = i
  return c
})

function play(p: MatchPoint) {
  if (!video.value) return
  video.value.currentTime = Math.max(0, p.t0 - 1)
  video.value.play().catch(() => {})
}

const key = (p: MatchPoint) => p.t0.toFixed(1)
function setWinner(p: MatchPoint, w: Side | null) {
  const o = { ...(props.match.settings.point_overrides || {}) }
  if (w === null && !o[key(p)]?.shots) delete o[key(p)]
  else o[key(p)] = { ...o[key(p)], winner: w }
  emit('correct', { point_overrides: o })
}
function ignore(p: MatchPoint) {
  const o = { ...(props.match.settings.point_overrides || {}) }
  o[key(p)] = { ...o[key(p)], ignore: true }
  emit('correct', { point_overrides: o })
}
const ignoredCount = computed(
  () => Object.values(props.match.settings.point_overrides || {}).filter((o) => o.ignore).length,
)
function restoreIgnored() {
  const o = Object.fromEntries(Object.entries(props.match.settings.point_overrides || {}).filter(([, v]) => !v.ignore))
  emit('correct', { point_overrides: o })
}
const shotsOf = (p: MatchPoint) => p.rallies.flatMap((r) => r.hits)
const sideName = (s: number) => (s >= 0 ? names.value[s] : '?')
const review = ref(false)
const boardAgrees = (p: MatchPoint) =>
  padel && p.broadcast_winner_end != null && p.broadcast_winner_end === p.winner_end
const unsure = (p: MatchPoint) =>
  !p.corrected && (p.incomplete || p.sure < 0.7 || (p.how === 'unknown' && !boardAgrees(p)))
const variants = ['glass', 'double_glass', 'bajada', 'bandeja', 'vibora']
const label = (kind: string) => t(`tennis.kinds.${kind}`)
function relabel(p: MatchPoint, time: number, event: Event) {
  const o = { ...props.match.settings.point_overrides }
  const old = o[key(p)]
  const shots = { ...old?.shots }
  const value = (event.target as HTMLSelectElement).value
  if (value) shots[time.toFixed(2)] = value
  else delete shots[time.toFixed(2)]
  if (!Object.keys(shots).length && !old?.winner) delete o[key(p)]
  else o[key(p)] = { ...old, shots }
  emit('correct', { point_overrides: o })
}
</script>

<template>
  <div class="grid">
    <section class="panel">
      <video
        ref="video"
        :src="src"
        controls
        preload="metadata"
        playsinline
        @timeupdate="now = ($event.target as HTMLVideoElement).currentTime"
      ></video>
      <small v-if="!job.has_output">{{ t('tennis.points.noHud') }}</small>
      <small v-else-if="job.video_stale">{{ t('tennis.points.stale') }}</small>
    </section>
    <section class="panel list">
      <header>
        <div class="stack tight">
          <h2>{{ t('tennis.points.title') }}</h2>
          <small>{{ t('tennis.points.help') }}</small>
        </div>
        <button v-if="ignoredCount" class="btn sm ghost" @click="restoreIgnored">
          {{ t('tennis.points.restore', ignoredCount) }}
        </button>
      </header>
      <label v-if="padel" class="row"
        ><input v-model="review" type="checkbox" /> {{ locale === 'fr' ? 'Points à vérifier' : 'Points to review' }} ·
        {{ match.points.filter(unsure).length }}
      </label>
      <ol class="points">
        <li
          v-for="(p, i) in match.points"
          v-show="!review || unsure(p)"
          :key="p.id"
          :class="{ on: i === current, corrected: p.corrected }"
        >
          <button class="go-to" @click="play(p)">
            <span class="time">{{ clock(p.t0) }}</span>
            <span class="score">{{ p.score_before.text }}</span>
            <span class="who"> <i class="ball" :title="t('tennis.points.server')">●</i> {{ sideName(p.server) }} </span>
            <span class="won" :class="{ unsure: unsure(p) }">
              → {{ p.incomplete && !p.corrected ? '?' : sideName(p.winner) }}
              <em v-if="p.incomplete && !p.corrected">{{
                locale === 'fr' ? 'Fin hors extrait' : 'End outside clip'
              }}</em>
              <em v-else-if="!p.corrected && boardAgrees(p)">{{ locale === 'fr' ? 'Score TV' : 'TV score' }}</em>
              <em v-else>{{ t(`tennis.how.${p.how}`) }}</em>
            </span>
          </button>
          <div class="shots">
            <span v-for="(h, k) in shotsOf(p)" :key="k" class="shot" :class="`s${h.side}`">
              <template v-if="padel">
                <button class="btn sm" @click="play({ ...p, t0: h.t })">▶ {{ h.t.toFixed(2) }} s</button>
                <button v-for="(at, idx) in h.wall_times" :key="idx" class="btn sm" @click="play({ ...p, t0: at })">
                  {{
                    h.wall?.split('_')[idx] === 'side'
                      ? locale === 'fr'
                        ? 'Latérale'
                        : 'Side'
                      : locale === 'fr'
                        ? 'Fond'
                        : 'Back'
                  }}
                  · {{ at.toFixed(2) }} s
                </button>
                <button v-if="h.wall_t != null && !h.relabelled" class="btn sm" @click="play({ ...p, t0: h.wall_t })">
                  {{
                    locale === 'fr'
                      ? h.wall === 'side'
                        ? 'Vitre latérale'
                        : 'Vitre de fond'
                      : h.wall === 'side'
                        ? 'Side glass'
                        : 'Back glass'
                  }}
                  · {{ h.wall_t.toFixed(2) }} s
                </button>
                <select
                  :aria-label="label(h.variant || h.kind)"
                  :value="h.variant || h.kind"
                  @change="relabel(p, h.t, $event)"
                >
                  <option v-for="name in [...KINDS, ...variants]" :key="name" :value="name">{{ label(name) }}</option>
                  <option v-if="h.relabelled" value="">
                    {{ locale === 'fr' ? 'Détection initiale' : 'Original detection' }}
                  </option>
                </select>
              </template>
              <template v-else>{{ label(h.kind) }}</template><template v-if="h.flight?.ok">
                · {{ Math.round(h.flight.speed_kmh) }}</template
              >
            </span>
            <small v-if="p.missed_before" class="warn">{{ t('tennis.points.missed', p.missed_before) }}</small>
          </div>
          <div class="fix row">
            <small>{{ t('tennis.points.wonBy') }}</small>
            <button
              v-for="(s, k) in ['A', 'B'] as Side[]"
              :key="s"
              class="btn sm"
              :class="{ active: p.winner === k }"
              @click="setWinner(p, s)"
            >
              {{ names[k] }}
            </button>
            <button v-if="p.corrected" class="btn sm ghost" @click="setWinner(p, null)">
              {{ t('tennis.points.auto') }}
            </button>
            <button class="btn sm ghost danger" @click="ignore(p)">{{ t('tennis.points.ignore') }}</button>
          </div>
        </li>
      </ol>
    </section>
  </div>
</template>

<style scoped>
.grid {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 3fr) minmax(320px, 2fr);
  align-items: start;
}
@media (max-width: 1100px) {
  .grid {
    grid-template-columns: 1fr;
  }
}
video {
  width: 100%;
  border-radius: var(--radius);
  background: #000;
}
.list {
  max-height: 80vh;
  overflow: auto;
}
.points {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}
.points li {
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 8px;
  display: grid;
  gap: 6px;
}
.points li.on {
  border-color: var(--accent);
}
.points li.corrected {
  border-left: 3px solid var(--accent-2);
}
.go-to {
  all: unset;
  cursor: pointer;
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  align-items: baseline;
}
.time {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.score {
  font-weight: 700;
}
.ball {
  color: #dcff5a;
  font-style: normal;
  font-size: 10px;
}
.won em {
  color: var(--muted);
  font-style: normal;
  font-size: 12px;
}
.won.unsure {
  color: var(--orange);
}
.shots {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.shot {
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 10px;
  background: var(--panel-2);
}
.shot.s0 {
  border: 1px solid var(--accent);
}
.shot.s1 {
  border: 1px solid var(--purple);
}
.warn {
  color: var(--orange);
}
.fix {
  gap: 6px;
}
</style>
