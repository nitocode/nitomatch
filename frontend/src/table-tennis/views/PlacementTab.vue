<script setup lang="ts">
// Where each player's balls land, on the half their opponent defends and as this opponent sees it (their end line at
// the bottom): the serves and the balls of the rally, as bounces to click or as nine zones with the points won there.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import TablePlan from '../components/TablePlan.vue'
import {
  DEPTHS,
  LANES,
  pct,
  type Hit,
  type Landing,
  type Match,
  type MatchPoint,
  type PlayerStats,
  type Ratio,
} from '../lib/api'
import { HALF_LONG_M, SHORT_M, WIDTH } from '../lib/table'

const props = defineProps<{ match: Match }>()
const emit = defineEmits<{ watch: [t: number] }>()
const { t } = useI18n()
const what = ref<'serves' | 'rally'>('serves')
const how = ref<'dots' | 'zones'>('dots')
type Spot = { h: Hit & { landing: Landing }; p: MatchPoint; won: boolean }
const picked = ref<Spot | null>(null)
const spots = computed(() =>
  ([0, 1] as const).map((side) =>
    props.match.points.flatMap((p) =>
      p.hits
        .filter(
          (h): h is Spot['h'] => h.side === side && !!h.landing && (what.value === 'serves' ? h.n === 1 : h.n > 1),
        )
        .map((h) => ({ h, p, won: p.winner === side })),
    ),
  ),
)
// the nine zones, from the net to the end line
const FROM = [0, SHORT_M, HALF_LONG_M]
const TO = [SHORT_M, HALF_LONG_M, 1.37]
const zones = computed(() =>
  ([0, 1] as const).map((side) => {
    const st = props.match.stats[side]
    const grid = what.value === 'serves' ? st.serve_grid : st.rally_grid
    const all = DEPTHS.flatMap((d, i) =>
      LANES.map((l, k) => ({ d, l, ...grid[d][l], x: (k * WIDTH) / 3, y: FROM[i], w: WIDTH / 3, h: TO[i] - FROM[i] })),
    )
    const most = Math.max(1, ...all.map((c) => c.n))
    return all.map((c) => ({ ...c, a: c.n ? 0.15 + 0.7 * (c.n / most) : 0 }))
  }),
)
const stats = computed(() => [props.match.stats['0'], props.match.stats['1']] as [PlayerStats, PlayerStats])
const ratio = (r: Ratio) => (r.n ? `${pct(r.value)} (${r.num}/${r.n})` : '–')
const zoneName = (d: string, l: string) => t('tt.zone', { depth: t(`tt.depth.${d}`), lane: t(`tt.lane.${l}`) })
const same = (p: PlayerStats) =>
  p.serve_same.zone ? `${zoneName(...p.serve_same.zone)} · ${ratio(p.serve_same)}` : '–'
</script>

<template>
  <div class="stack big">
    <section class="panel">
      <div class="spread">
        <div class="row">
          <span class="row" role="group">
            <button
              v-for="w in ['serves', 'rally'] as const"
              :key="w"
              type="button"
              class="btn sm"
              :class="{ active: what === w }"
              :aria-pressed="what === w"
              @click="((what = w), (picked = null))"
            >
              {{ t(`tt.placement.${w}`) }}
            </button>
          </span>
          <span class="row" role="group">
            <button
              v-for="h in ['dots', 'zones'] as const"
              :key="h"
              type="button"
              class="btn sm"
              :class="{ active: how === h }"
              :aria-pressed="how === h"
              @click="how = h"
            >
              {{ t(`tt.placement.${h}`) }}
            </button>
          </span>
        </div>
        <div v-if="how === 'dots'" class="row">
          <span class="named"
            ><svg width="14" height="14"><circle cx="7" cy="7" r="5" class="legend full" /></svg
            >{{ t('tt.placement.won') }}</span
          >
          <span class="named"
            ><svg width="14" height="14"><circle cx="7" cy="7" r="5" class="legend" /></svg
            >{{ t('tt.placement.lost') }}</span
          >
        </div>
      </div>
      <small>{{ t('tt.placement.help') }}</small>
    </section>

    <div class="sides">
      <section v-for="side in [0, 1] as const" :key="side" class="panel">
        <h2 class="named">
          <i class="key" :class="`s${side}`"></i>{{ t('tt.placement.of', { name: match.names[side] }) }}
        </h2>
        <TablePlan half :margin="0.14" :label="t('tt.placement.of', { name: match.names[side] })">
          <template #default="{ at }">
            <template v-if="how === 'zones'">
              <g v-for="c in zones[side]" :key="`${c.d}${c.l}`">
                <rect
                  :x="c.x + 0.006"
                  :y="c.y + 0.006"
                  :width="c.w - 0.012"
                  :height="c.h - 0.012"
                  rx="0.015"
                  :class="`z${side}`"
                  :fill-opacity="c.a"
                  class="zone"
                />
                <template v-if="c.n">
                  <text :x="c.x + c.w / 2" :y="c.y + c.h / 2" text-anchor="middle" class="n">{{ c.n }}</text>
                  <text :x="c.x + c.w / 2" :y="c.y + c.h / 2 + 0.085" text-anchor="middle" class="w">{{
                    t('tt.placement.share', { p: pct(c.won / c.n) })
                  }}</text>
                </template>
              </g>
            </template>
            <g v-else>
              <circle
                v-for="(s, k) in spots[side]"
                :key="k"
                :cx="at(s.h.landing.x, s.h.landing.y).x"
                :cy="at(s.h.landing.x, s.h.landing.y).y"
                r="0.024"
                class="spot"
                :class="[`z${side}`, { won: s.won, on: picked?.h === s.h }]"
                tabindex="0"
                role="button"
                :aria-label="`${t(`tt.kinds.${s.h.kind}`)}, ${zoneName(s.h.landing.depth, s.h.landing.lane)}, ${t(s.won ? 'tt.placement.won' : 'tt.placement.lost')}`"
                @click="picked = s"
                @keydown.enter="picked = s"
              >
                <title>
                  {{ t(`tt.kinds.${s.h.kind}`) }}{{ s.h.speed_kmh != null ? ` · ${Math.round(s.h.speed_kmh)} km/h` : ''
                  }}{{ s.h.spin ? ` · ${t(`tt.spins.${s.h.spin}`)}` : '' }} ·
                  {{ zoneName(s.h.landing.depth, s.h.landing.lane) }} ·
                  {{ t(s.won ? 'tt.placement.won' : 'tt.placement.lost') }}
                </title>
              </circle>
            </g>
          </template>
        </TablePlan>
        <small>{{ t('tt.placement.count', { n: spots[side].length }, spots[side].length) }}</small>
        <p v-if="picked && picked.h.side === side" class="picked row">
          <b>{{ t(`tt.kinds.${picked.h.kind}`) }}</b>
          <span v-if="picked.h.speed_kmh != null">{{ Math.round(picked.h.speed_kmh) }} km/h</span>
          <span v-if="picked.h.spin">{{ t(`tt.spins.${picked.h.spin}`) }}</span>
          <span>{{ zoneName(picked.h.landing.depth, picked.h.landing.lane) }}</span>
          <span class="muted">{{ picked.p.score_before.points.join(' – ') }}</span>
          <button type="button" class="btn sm" @click="emit('watch', picked.h.t)">{{ t('tt.placement.see') }}</button>
        </p>
        <small v-else-if="how === 'dots' && spots[side].length">{{ t('tt.placement.pick') }}</small>
        <table>
          <tbody v-if="what === 'serves'">
            <tr>
              <td>{{ t('tt.placement.longServes') }}</td>
              <td class="num">{{ ratio(stats[side].serve_long) }}</td>
            </tr>
            <tr>
              <td>{{ t('tt.placement.same') }}</td>
              <td class="num">{{ same(stats[side]) }}</td>
            </tr>
          </tbody>
          <tbody v-else>
            <tr>
              <td>{{ t('tt.placement.longBalls') }}</td>
              <td class="num">{{ ratio(stats[side].rally_long) }}</td>
            </tr>
            <tr>
              <td>{{ t('tt.placement.middle') }}</td>
              <td class="num">{{ ratio(stats[side].rally_middle) }}</td>
            </tr>
          </tbody>
        </table>
      </section>
    </div>
  </div>
</template>

<style scoped>
.sides :deep(.table-plan) {
  max-height: 440px;
}
.sides {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr));
}
.legend {
  fill: none;
  stroke: var(--text);
  stroke-width: 2;
}
.legend.full {
  fill: var(--text);
}
.zone.z0 {
  fill: var(--side-0);
}
.zone.z1 {
  fill: var(--side-1);
}
.n,
.w {
  fill: #fff;
  paint-order: stroke;
  stroke: rgba(10, 18, 26, 0.75);
  stroke-width: 0.016px;
}
.n {
  font-size: 0.12px;
  font-weight: 700;
}
.w {
  font-size: 0.055px;
}
.spot {
  fill: rgba(10, 18, 26, 0.35);
  stroke-width: 0.012;
  cursor: pointer;
}
.spot.z0 {
  stroke: var(--side-0);
}
.spot.z1 {
  stroke: var(--side-1);
}
.spot.won.z0 {
  fill: var(--side-0);
}
.spot.won.z1 {
  fill: var(--side-1);
}
.spot:hover,
.spot.on,
.spot:focus-visible {
  outline: none;
  stroke: #fff;
  stroke-width: 0.018;
}
.picked {
  padding: 8px 10px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
</style>
