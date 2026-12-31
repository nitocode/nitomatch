<script setup lang="ts">
// The match's figures side by side, each ratio with what it is out of, and where each player stood (heat maps on
// their own half, seen from their baseline).
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import CourtPlan from '../components/CourtPlan.vue'
import { KINDS, pct, type Match, type Person, type PlayerStats, type Ratio } from '../lib/api'
import { court } from '../lib/court'
import { personName } from '../lib/four'
import { usePadel } from '../lib/sport'
const padel = usePadel()
const { NET_Y } = court(padel)

const props = defineProps<{ match: Match }>()
const { t } = useI18n()
const variants = computed(() => {
  const totals: Record<string, number[]> = {}
  if (padel)
    for (const point of props.match.points)
      for (const rally of point.rallies)
        for (const hit of rally.hits) {
          if (hit.variant) (totals[hit.variant] ??= [0, 0])[hit.side]++
        }
  return totals
})
const s = computed(() => [props.match.stats['0'], props.match.stats['1']] as [PlayerStats, PlayerStats])
const names = computed(() => props.match.names)
const ratio = (r: Ratio) => (r.value == null ? '–' : `${pct(r.value)} (${r.num}/${r.n})`)
const mean = (v: number | null, unit: string) => (v == null ? '–' : `${v.toFixed(1)} ${unit}`)

type Row = { label: string; get: (p: PlayerStats) => string }
const rows = computed<Row[]>(() => [
  { label: t('tennis.stats.pointsWon'), get: (p) => `${p.points_won} / ${p.points}` },
  { label: t('tennis.stats.firstIn'), get: (p) => ratio(p.first_serve_in) },
  { label: t('tennis.stats.wonFirst'), get: (p) => ratio(p.won_on_first) },
  { label: t('tennis.stats.wonSecond'), get: (p) => ratio(p.won_on_second) },
  { label: t('tennis.stats.aces'), get: (p) => String(p.aces) },
  { label: t('tennis.stats.doubleFaults'), get: (p) => `${p.double_faults.num}` },
  { label: t('tennis.stats.returnWon'), get: (p) => ratio(p.return_won) },
  { label: t('tennis.stats.winners'), get: (p) => String(p.winners) },
  { label: t('tennis.stats.errors'), get: (p) => String(p.errors) },
  { label: t('tennis.stats.serveSpeed'), get: (p) => speed(p, 'serve_first') },
  { label: t('tennis.stats.forehandSpeed'), get: (p) => speed(p, 'forehand') },
  { label: t('tennis.stats.backhandSpeed'), get: (p) => speed(p, 'backhand') },
  { label: t('tennis.stats.deep'), get: (p) => (p.depth.n ? `${pct(p.depth.deep / p.depth.n)} (${p.depth.n})` : '–') },
  {
    label: t('tennis.stats.cross'),
    get: (p) => (p.direction.n ? `${pct(p.direction.cross / p.direction.n)} (${p.direction.n})` : '–'),
  },
  { label: t('tennis.stats.clearance'), get: (p) => mean(p.net_clearance.value, 'm') },
  { label: t('tennis.stats.behind'), get: (p) => mean(p.behind_baseline.value, 'm') },
  { label: t('tennis.stats.offCentre'), get: (p) => mean(p.off_centre.value, 'm') },
  { label: t('tennis.stats.atNet'), get: (p) => ratio(p.at_net) },
  { label: t('tennis.stats.run'), get: (p) => mean(p.run_per_point.value, 'm') },
])
function speed(p: PlayerStats, k: string) {
  const v = p.speed[k]
  return v ? `${Math.round(v.mean)} / ${Math.round(v.max)} km/h (${v.n})` : '–'
}

// heat maps: cells of the folded half (rows from the net back), drawn on end A's half
const heat = computed(() => {
  const h = props.match.heatmap
  return (['0', '1'] as const).map((side) => {
    const g = h.grids[side]
    const max = Math.max(1, ...g.flat())
    const cells: { x: number; y: number; a: number }[] = []
    g.forEach((row, r) =>
      row.forEach((v, c) => {
        if (v > 0) cells.push({ x: h.x0 + c * h.cell_m, y: NET_Y - (r + 1) * h.cell_m, a: Math.sqrt(v / max) })
      }),
    )
    return { cells, size: h.cell_m }
  })
})
/** padel: the four, one by one */
const people = computed(() => props.match.people ?? [])
const each = computed<{ label: string; get: (p: Person) => string }[]>(() => [
  { label: t('tennis.padel.people.distance'), get: (p) => `${Math.round(p.distance_m)} m` },
  { label: t('tennis.padel.people.shots'), get: (p) => String(p.shots) },
  { label: t('tennis.padel.people.energyMin'), get: (p) => `${Math.round(p.energy_min)} %` },
  { label: t('tennis.padel.people.energyEnd'), get: (p) => `${Math.round(p.energy_end)} %` },
])
const m = computed(() => props.match.stats.match)
</script>

<template>
  <div class="stack big">
    <section class="panel">
      <div class="figures">
        <div>
          <b>{{ m.points }}</b><small>{{ t('tennis.stats.points') }}</small>
        </div>
        <div>
          <b>{{ m.rally_mean ?? '–' }}</b><small>{{ t('tennis.stats.rallyMean') }}</small>
        </div>
        <div>
          <b>{{ m.rally_max ?? '–' }}</b><small>{{ t('tennis.stats.rallyMax') }}</small>
        </div>
        <div>
          <b>{{ pct(m.short_rallies.value) }}</b><small>{{ t('tennis.stats.short') }}</small>
        </div>
      </div>
    </section>
    <section class="panel table-wrap">
      <table>
        <thead>
          <tr>
            <th></th>
            <th class="num">{{ names[0] }}</th>
            <th class="num">{{ names[1] }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in rows" :key="r.label">
            <td>{{ r.label }}</td>
            <td class="num">{{ r.get(s[0]) }}</td>
            <td class="num">{{ r.get(s[1]) }}</td>
          </tr>
        </tbody>
      </table>
      <small>{{ t('tennis.stats.seenOnly') }}</small>
    </section>
    <section v-if="people.length" class="panel table-wrap">
      <h2>{{ t('tennis.padel.people.title') }}</h2>
      <table>
        <thead>
          <tr>
            <th></th>
            <th v-for="(p, k) in people" :key="k" class="num">{{ personName(p, k) }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in each" :key="r.label">
            <td>{{ r.label }}</td>
            <td v-for="(p, k) in people" :key="k" class="num">{{ r.get(p) }}</td>
          </tr>
        </tbody>
      </table>
      <small>{{ t('tennis.padel.people.help') }}</small>
    </section>
    <section class="panel table-wrap">
      <h2>{{ t('tennis.stats.shots') }}</h2>
      <table>
        <thead>
          <tr>
            <th></th>
            <th class="num">{{ names[0] }}</th>
            <th class="num">{{ names[1] }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="k in KINDS" :key="k">
            <td>{{ t(`tennis.kinds.${k}`) }}</td>
            <td class="num">{{ s[0].shots[k] || 0 }}</td>
            <td class="num">{{ s[1].shots[k] || 0 }}</td>
          </tr>
          <tr v-for="(counts, name) in variants" :key="name">
            <td>↳ {{ t(`tennis.kinds.${name}`) }}</td>
            <td class="num">{{ counts[0] }}</td>
            <td class="num">{{ counts[1] }}</td>
          </tr>
        </tbody>
      </table>
    </section>
    <section class="panel">
      <h2>{{ t('tennis.stats.where') }}</h2>
      <div class="heat">
        <div v-for="(h, i) in heat" :key="i" class="stack tight">
          <b>{{ names[i] }}</b>
          <CourtPlan half="A" :back="7">
            <template #default="{ x, y }">
              <rect
                v-for="(c, k) in h.cells"
                :key="k"
                :x="x(c.x)"
                :y="y(c.y + h.size)"
                :width="h.size"
                :height="h.size"
                :fill="i === 0 ? '#4fd8ff' : '#b48cff'"
                :fill-opacity="0.15 + 0.75 * c.a"
              />
            </template>
          </CourtPlan>
        </div>
      </div>
      <small>{{ t('tennis.stats.whereHelp') }}</small>
    </section>
  </div>
</template>

<style scoped>
.heat {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
}
</style>
