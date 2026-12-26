<script setup lang="ts">
// The match's figures: how it went (the lead, game by game), then the two players on the same measures: serve and
// receive, the three phases of play the coaches use, the length of the rallies, how the points end, the strokes.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import LeadChart from '../components/LeadChart.vue'
import Versus, { type Line } from '../components/Versus.vue'
import { KINDS, pct, PHASES, type Match, type MatchPoint, type Mean, type PlayerStats, type Ratio } from '../lib/api'

const props = defineProps<{ match: Match }>()
const emit = defineEmits<{ watch: [t: number] }>()
const { t } = useI18n()
const s = computed(() => [props.match.stats['0'], props.match.stats['1']] as [PlayerStats, PlayerStats])
const m = computed(() => props.match.stats.match)
const names = computed(() => props.match.names)

const games = computed(() => {
  const out: { n: number; points: { p: MatchPoint; i: number }[] }[] = []
  props.match.points.forEach((p, i) => {
    const n = p.score_before.games[0] + p.score_before.games[1] + 1
    if (out[out.length - 1]?.n !== n) out.push({ n, points: [] })
    out[out.length - 1].points.push({ p, i })
  })
  return out
})
const watchPoint = (i: number) => emit('watch', props.match.points[i].t0)

const of = (r: Ratio) => (r.n ? `${r.num}/${r.n}` : '')
/** a share, its bar out of 100 % */
const share = (label: string, get: (p: PlayerStats) => Ratio, hint?: string): Line => {
  const [a, b] = [get(s.value[0]), get(s.value[1])]
  return {
    label,
    hint,
    a: a.value,
    b: b.value,
    textA: pct(a.value),
    textB: pct(b.value),
    ofA: of(a),
    ofB: of(b),
    most: 1,
  }
}
/** a count, its bar against the larger of the two (and of `among`, for lines drawn on one scale) */
const count = (label: string, get: (p: PlayerStats) => number, most?: number): Line => {
  const [a, b] = [get(s.value[0]), get(s.value[1])]
  return { label, a, b, textA: String(a), textB: String(b), most: most ?? Math.max(1, a, b) }
}
const mean = (label: string, get: (p: PlayerStats) => Mean, unit: string, digits = 2): Line => {
  const [a, b] = [get(s.value[0]), get(s.value[1])]
  const text = (v: Mean) => (v.value == null ? '–' : `${v.value.toFixed(digits)} ${unit}`)
  const top = Math.max(0.01, a.value ?? 0, b.value ?? 0)
  return {
    label,
    a: a.value,
    b: b.value,
    textA: text(a),
    textB: text(b),
    ofA: a.n ? `(${a.n})` : '',
    ofB: b.n ? `(${b.n})` : '',
    most: top,
  }
}

const face = computed<Line[]>(() => [
  count(t('tt.stats.pointsWon'), (p) => p.points_won, m.value.points),
  share(t('tt.stats.serveWon'), (p) => p.serve_won),
  share(t('tt.stats.receiveWon'), (p) => p.receive_won),
  share(t('tt.stats.serveDirect'), (p) => p.serve_direct),
  share(t('tt.stats.receiveErrors'), (p) => p.receive_errors),
  share(t('tt.stats.tight'), (p) => p.tight),
  count(t('tt.stats.bestRun'), (p) => p.best_run),
])
const phases = computed<Line[]>(() =>
  PHASES.map((k) => ({
    ...share(t(`tt.stats.phase.${k}`), (p) => p.phases[k].scoring),
    hint: t('tt.stats.usage', { a: pct(s.value[0].phases[k].usage.value), b: pct(s.value[1].phases[k].usage.value) }),
  })),
)
const lengths = computed<Line[]>(() =>
  Object.keys(s.value[0].lengths).map((k) => share(t('tt.stats.length', { n: k }), (p) => p.lengths[k])),
)
const moments = computed<Line[]>(() =>
  (['start', 'middle', 'end'] as const).map((k) => share(t(`tt.stats.moment.${k}`), (p) => p.moments[k])),
)
const ENDS = ['winners', 'net', 'out', 'missed', 'serve_fault'] as const
const ends = computed<Line[]>(() => {
  const most = Math.max(1, ...ENDS.flatMap((k) => s.value.map((p) => p.ends[k])))
  return ENDS.map((k) => count(t(`tt.stats.end.${k}`), (p) => p.ends[k], most))
})
const shots = computed<Line[]>(() => [
  share(t('tt.stats.errorRate', { stroke: t('tt.strokes.forehand') }), (p) => p.strokes.forehand.error_rate),
  share(t('tt.stats.errorRate', { stroke: t('tt.strokes.backhand') }), (p) => p.strokes.backhand.error_rate),
  mean(t('tt.stats.behind'), (p) => p.behind_table, 'm'),
  mean(t('tt.stats.clearance'), (p) => p.net_clearance, 'm'),
  mean(t('tt.stats.run'), (p) => p.run_per_point, 'm', 1),
])
const SPINS = ['topspin', 'backspin'] as const
const spins = computed<Line[]>(() =>
  s.value.every((p) => p.spins)
    ? SPINS.map((k) =>
        share(t(`tt.stats.spin.${k}`), ({ spins: x }) => {
          const n = x!.topspin + x!.backspin
          return { value: n ? x![k] / n : null, num: x![k], n }
        }),
      )
    : [],
)
const kinds = computed(() => KINDS.filter((k) => s.value.some((p) => p.kinds[k])))
const speed = (p: PlayerStats, k: (typeof KINDS)[number]) => {
  const v = p.speed[k]
  return v ? `${Math.round(v.value)} / ${Math.round(v.max)}` : '–'
}
const FIGURES = computed(() => [
  [String(m.value.points), t('tt.stats.points')],
  [m.value.rally_mean == null ? '–' : m.value.rally_mean.toFixed(1), t('tt.stats.rallyMean')],
  [String(m.value.rally_max ?? '–'), t('tt.stats.rallyMax')],
  [m.value.seconds_mean == null ? '–' : m.value.seconds_mean.toFixed(1), t('tt.stats.seconds')],
  [pct(m.value.within_four.value), t('tt.stats.within')],
  [pct(m.value.play_share), t('tt.stats.playShare')],
])
</script>

<template>
  <div class="stack big">
    <section class="panel">
      <div class="figures">
        <div v-for="[value, label] in FIGURES" :key="label">
          <b>{{ value }}</b><small>{{ label }}</small>
        </div>
      </div>
    </section>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('tt.stats.thread') }}</h2>
          <small>{{ t('tt.stats.threadHelp') }}</small>
        </div>
        <div class="row">
          <span v-for="k in [0, 1]" :key="k" class="named"><i class="key" :class="`s${k}`"></i>{{ names[k] }}</span>
        </div>
      </header>
      <div class="games">
        <div v-for="g in games" :key="g.n" class="stack tight">
          <b>{{ t('tt.stats.game', { n: g.n }) }}</b>
          <LeadChart :points="g.points" :names="names" @go="watchPoint" />
        </div>
      </div>
    </section>

    <div class="pair">
      <section class="panel">
        <h2>{{ t('tt.stats.faceToFace') }}</h2>
        <Versus :lines="face" :names="names" />
        <small>{{ t('tt.stats.faceHelp') }}</small>
      </section>
      <section class="panel">
        <h2>{{ t('tt.stats.phases') }}</h2>
        <Versus :lines="phases" :names="names" />
        <small>{{ t('tt.stats.phasesHelp') }}</small>
      </section>
      <section class="panel">
        <h2>{{ t('tt.stats.lengths') }}</h2>
        <Versus :lines="lengths" :names="names" />
        <small>{{ t('tt.stats.lengthsHelp') }}</small>
      </section>
      <section class="panel">
        <h2>{{ t('tt.stats.moments') }}</h2>
        <Versus :lines="moments" :names="names" />
      </section>
      <section class="panel">
        <h2>{{ t('tt.stats.ends') }}</h2>
        <Versus :lines="ends" :names="names" />
      </section>
      <section class="panel">
        <h2>{{ t('tt.stats.shots') }}</h2>
        <Versus :lines="[...shots, ...spins]" :names="names" />
        <small v-if="spins.length">{{ t('tt.stats.spinHelp') }}</small>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{{ t('tt.stats.shot') }}</th>
                <template v-for="k in [0, 1]" :key="k">
                  <th class="num">{{ names[k] }}</th>
                  <th class="num">km/h ({{ t('tt.stats.mean') }} / {{ t('tt.stats.max') }})</th>
                </template>
              </tr>
            </thead>
            <tbody>
              <tr v-for="k in kinds" :key="k">
                <td>{{ t(`tt.kinds.${k}`) }}</td>
                <template v-for="(p, i) in s" :key="i">
                  <td class="num">{{ p.kinds[k] || 0 }}</td>
                  <td class="num">{{ speed(p, k) }}</td>
                </template>
              </tr>
            </tbody>
          </table>
        </div>
        <small>{{ t('tt.live.estimate') }}</small>
      </section>
    </div>
  </div>
</template>

<style scoped>
.games {
  display: grid;
  gap: 18px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 360px), 1fr));
}
.pair {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr));
  align-items: start;
}
</style>
