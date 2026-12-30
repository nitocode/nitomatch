<script setup lang="ts">
// Beside the video, what is happening at this moment: the point and its clock, the strokes and the speed of the last
// one, a card per player that fills as they hit, and the bounces landing on the table one after the other.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { type Match } from '../lib/api'
import { fromTheSide, gameOf, howKey, inPlay, landingsAt, liveOf, pointAt, scoreAt } from '../lib/play'
import TablePlan from './TablePlan.vue'

const props = defineProps<{ match: Match; time: { now: number } }>()
const now = computed(() => props.time.now)
const { t } = useI18n()
const at = computed(() => pointAt(props.match.points, now.value))
const point = computed(() => props.match.points[at.value])
const on = computed(() => inPlay(point.value, now.value))
const live = computed(() => (point.value ? liveOf(point.value, now.value) : null))
const score = computed(() => scoreAt(props.match, now.value))
const over = computed(() => !!point.value && now.value >= point.value.t1)
const clock = computed(() => {
  const p = point.value
  return p ? Math.max(0, Math.min(now.value, p.t1) - p.t0) : 0
})
const landings = computed(() => (point.value ? landingsAt(point.value, now.value) : []))
const lying = computed(() => fromTheSide(props.match))
const server = computed(() => (over.value ? score.value?.server : point.value?.server) ?? score.value?.server ?? 0)
const fresh = (k: number) => k === landings.value.length - 1
const placeName = computed(() => {
  const l = landings.value[landings.value.length - 1]
  return l ? t('tt.zone', { depth: t(`tt.depth.${l.depth}`), lane: t(`tt.lane.${l.lane}`) }) : t('tt.live.none')
})
</script>

<template>
  <section class="live" :class="{ quiet: !on }">
    <div v-if="score" class="strip">
      <div>
        <small>{{ t('tt.live.game', { n: gameOf(score) }) }}</small>
        <b>{{ point ? t('tt.live.point', { n: at + 1 }) : '–' }}</b>
      </div>
      <div>
        <small>{{ t('tt.live.time') }}</small>
        <b>{{ clock.toFixed(1) }} s</b>
      </div>
      <div>
        <small>{{ t('tt.live.strokes') }}</small>
        <b>{{ live?.hits.length ?? 0 }}</b>
      </div>
      <div class="speed">
        <small>{{ t('tt.live.lastSpeed') }}</small>
        <b v-if="live?.last?.speed_kmh != null"
          >{{ Math.round(live.last.speed_kmh) }} <em>{{ t('tt.live.kmh') }}</em></b
        >
        <b v-else>–</b>
      </div>
    </div>

    <div v-if="score" class="players">
      <article
        v-for="s in [0, 1] as const"
        :key="s"
        class="player"
        :class="[`p${s}`, { won: over && on && point?.winner === s }]"
      >
        <header>
          <span class="named"
            ><i class="key" :class="`s${s}`"></i><b>{{ match.names[s] }}</b>
            <i
              v-if="server === s"
              class="serving"
              :title="t('tt.live.serving')"
              role="img"
              :aria-label="t('tt.live.serving')"
            ></i>
          </span>
          <span class="games" :title="t('tt.setup.games')">{{ score.games[s] }}</span>
        </header>
        <div class="big">{{ score.points[s] }}</div>
        <dl>
          <div>
            <dt>{{ t('tt.live.strokes') }}</dt>
            <dd>{{ live?.sides[s].strokes ?? 0 }}</dd>
          </div>
          <div>
            <dt>{{ t('tt.live.top') }}</dt>
            <dd>{{ live?.sides[s].top != null ? `${Math.round(live.sides[s].top!)} km/h` : '–' }}</dd>
          </div>
        </dl>
      </article>
    </div>

    <p class="end" role="status">
      <template v-if="point && over && on">
        <i class="key" :class="`s${point.winner}`"></i>
        <b>{{ t('tt.live.wins', { name: match.names[point.winner] }) }}</b> ·
        {{ t(`tt.how.${howKey(point)}`, { name: match.names[1 - point.winner] }) }}
      </template>
      <template v-else-if="live?.last && on">
        <i class="key" :class="`s${live.last.side}`"></i>
        <b>{{ t(`tt.kinds.${live.last.kind}`) }}</b>
        <template v-if="live.last.stroke"> · {{ t(`tt.strokes.${live.last.stroke}`) }}</template>
        <template v-if="live.last.spin"> · {{ t(`tt.spins.${live.last.spin}`) }}</template>
      </template>
      <span v-else class="muted">{{ t('tt.live.between') }}</span>
    </p>

    <div class="landings">
      <div class="spread">
        <small>{{ t('tt.live.landings') }}</small>
        <small>{{ placeName }}</small>
      </div>
      <TablePlan :lying="lying" :margin="0.2" :label="t('tt.live.landings')">
        <template #default="{ at: place }">
          <g v-for="(l, k) in landings" :key="`${at}-${l.n}`" :class="[`b${l.side}`, { fresh: fresh(k) }]">
            <circle :cx="place(l.x, l.y).x" :cy="place(l.x, l.y).y" r="0.055" class="spot" />
            <circle v-if="fresh(k)" :cx="place(l.x, l.y).x" :cy="place(l.x, l.y).y" r="0.055" class="ring" />
            <text :x="place(l.x, l.y).x" :y="place(l.x, l.y).y + 0.026" text-anchor="middle">{{ l.n }}</text>
          </g>
        </template>
      </TablePlan>
    </div>
    <small class="note">{{ t('tt.live.estimate') }}</small>
  </section>
</template>

<style scoped>
.live {
  display: grid;
  gap: 12px;
  align-content: start;
  min-width: 0;
}
.strip {
  display: grid;
  grid-template-columns: repeat(4, auto);
  justify-content: space-between;
  gap: 6px 14px;
  padding: 10px 14px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--panel-2);
}
.strip > div {
  display: grid;
}
.strip b {
  font-size: 18px;
  font-variant-numeric: tabular-nums;
}
.strip em {
  font-style: normal;
  font-size: 12px;
  color: var(--muted);
}
.strip .speed b {
  color: var(--accent-2);
}
.players {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}
.player {
  border: 1px solid var(--line);
  border-top-width: 3px;
  border-radius: var(--radius);
  padding: 10px 12px;
  background: var(--panel);
  display: grid;
  gap: 4px;
  min-width: 0;
  transition:
    box-shadow 0.25s,
    border-color 0.25s;
}
.player.p0 {
  border-top-color: var(--side-0);
}
.player.p1 {
  border-top-color: var(--side-1);
}
.player.won.p0 {
  box-shadow: 0 0 0 1px var(--side-0);
}
.player.won.p1 {
  box-shadow: 0 0 0 1px var(--side-1);
}
.player header {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  align-items: center;
}
.player header b {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.serving {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #fff;
  flex: none;
}
.games {
  min-width: 24px;
  padding: 1px 7px;
  border-radius: 4px;
  background: var(--panel-2);
  border: 1px solid var(--line);
  text-align: center;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.big {
  font-size: 46px;
  line-height: 1;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.player dl {
  margin: 4px 0 0;
  display: grid;
  gap: 2px;
}
.player dl > div {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 13px;
}
.player dt {
  color: var(--muted);
}
.player dd {
  margin: 0;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.end {
  min-height: 24px;
  display: flex;
  gap: 6px;
  align-items: center;
}
.quiet .strip,
.quiet .landings {
  opacity: 0.6;
}
.landings {
  display: grid;
  gap: 4px;
}
.landings :deep(.table-plan) {
  max-height: 300px;
}
.b0 .spot {
  fill: var(--fill-0);
}
.b1 .spot {
  fill: var(--fill-1);
}
.spot {
  opacity: 0.55;
  stroke: #0e1822;
  stroke-width: 0.012;
}
.fresh .spot {
  opacity: 1;
}
.ring {
  fill: none;
  stroke: #fff;
  stroke-width: 0.014;
  transform-box: fill-box;
  transform-origin: center;
  animation: drop 0.7s ease-out both;
}
@keyframes drop {
  from {
    transform: scale(0.6);
    opacity: 1;
  }
  to {
    transform: scale(2.6);
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .ring {
    animation: none;
  }
}
.landings text {
  fill: #fff;
  font-size: 0.07px;
  font-weight: 700;
  pointer-events: none;
}
.note {
  font-size: 12px !important;
}
</style>
