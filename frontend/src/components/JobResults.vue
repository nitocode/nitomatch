<script setup lang="ts">
/**
 * Result tabs of an analysis (HUD video, rallies & score, statistics, coaching, 3D replay).
 * Used by the job page and by the demo (which feeds it a simulated stats.json).
 */
import { computed, defineAsyncComponent, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import CourtHeatmap from './CourtHeatmap.vue'
import MatchTabs from './match/MatchTabs.vue'
import PendingBar from './match/PendingBar.vue'
import ReviewLayout from './match/ReviewLayout.vue'
import RallyReview from './RallyReview.vue'
import {
  fmtDuration,
  type CoachItem,
  type CoachLevel,
  type Hand,
  type CoachMetrics,
  type HitInfo,
  type JobSettings,
  type RallyInfo,
  type Stats,
  type Text,
} from '../lib/api'
import {
  changesOf,
  correctSeconds,
  draftOf,
  keepDraft,
  restoreDraft,
  type Corrections,
  type Draft,
} from '../lib/corrections'
import type { ReplayRequest, ReplayScene } from '../lib/replay'
import { about } from '../lib/review'

const ReplayPanel = defineAsyncComponent(() => import('./ReplayPanel.vue'))

const props = defineProps<{
  stats: Stats
  /** the results can be corrected (real analyses): winners, shots, names, score */
  editable?: boolean
  /** the settings the results were made with */
  settings?: JobSettings | null
  /** where this browser keeps what was changed and not computed yet */
  draftKey?: string
  /** the corrections are being computed (the results shown are the previous ones) */
  busy?: boolean
  /** 0..1 while they are */
  progress?: number | null
  /** said in the bar: why it waits, what went wrong, that it is done */
  note?: string
  error?: string
  done?: string
  /** the video's time (s): the rally being played is marked in the list beside it */
  now?: number | null
  /** the HUD video was drawn before the last corrections */
  videoStale?: boolean
  /** the HUD video is being drawn again (the results stay on screen): how far (0..1), what it waits for */
  drawing?: boolean
  drawProgress?: number | null
  /** the time the drawing still takes, in words (lib/left.ts) */
  drawLeft?: string
  drawNote?: string
  /** the drawing is being cancelled */
  cancelling?: boolean
  /** builds the 3D scene of a moment; no 3D tab without it */
  loadReplay?: (t0: number, t1: number) => Promise<ReplayScene>
}>()
const emit = defineEmits<{ seek: [t: number]; apply: [changes: Corrections]; redraw: []; cancelDraw: [] }>()
const tab = defineModel<'video' | 'rallies' | 'stats' | 'coach' | 'replay' | 'export'>('tab', { default: 'video' })
const slots = defineSlots<{ video(): unknown; export?(): unknown }>()
const { t, n, locale } = useI18n()

const stats = computed(() => props.stats)
// the 3D replay needs the shuttle; the export tab only exists where there is something to export (not in the demo)
const tabs = computed(() =>
  (['video', 'rallies', 'stats', 'coach', 'replay', 'export'] as const).filter(
    (k) => (k !== 'replay' || (props.loadReplay && stats.value.events)) && (k !== 'export' || !!slots.export),
  ),
)
// ------------------------------------------------------------- corrections
// what the results have (their settings), and the draft: what the owner changed on screen since. The draft is
// never put back to the settings: once computed they say the same, and a correction that fails leaves it waiting.
const saved = computed(() => draftOf(props.settings ?? props.stats.settings, props.stats.players.length))
const draft = ref<Draft>(restoreDraft(props.draftKey, saved.value, props.stats))
const changed = computed(() => changesOf(draft.value, saved.value))
watch([draft, changed], () => keepDraft(props.draftKey, draft.value, changed.value))
const seconds = computed(() => correctSeconds(props.stats))
const renderSeconds = computed(() => props.stats.timings?.render_s ?? null)

function seek(time: number) {
  tab.value = 'video'
  emit('seek', time)
}
function pick(id: string) {
  const asked = tabs.value.find((k) => k === id)
  if (asked) tab.value = asked
}

// ------------------------------------------------------------- 3D replay
const replayReq = ref<ReplayRequest | null>(null)
function replay(r: RallyInfo) {
  replayReq.value = { t0: Math.max(0, r.start_t - 1), t1: r.end_t + 1.5, rally: r.index }
  tab.value = 'replay'
}
const rallyOf = (index: number) => stats.value.events?.rallies.find((r) => r.index === index)

const pct = (v: number) => `${Math.round(v)} %`
const ev = computed(() => stats.value.events ?? null)
const teamColor = (side: number) => stats.value.players.find((p) => p.side === side)?.color ?? '#888'
const playerOf = (pid: number) => stats.value.players.find((p) => p.pid === pid)
const metres = (v: number | null | undefined, signed = false) =>
  v === null || v === undefined ? '—' : `${signed && v > 0 ? '+' : ''}${n(v, { maximumFractionDigits: 2 })} m`
/** how a shot was played, as the HUD says it: side of the stroke, where it went, contact height or jump */
function played(h: HitInfo): string {
  const parts: string[] = []
  if (h.stroke) parts.push(t('stroke.' + h.stroke))
  if (h.course) parts.push(t('course.' + h.course))
  if (h.jump_m && (h.detail === 'smash' || h.detail === 'net_kill'))
    parts.push(t('rallies.jump', { cm: Math.round(h.jump_m * 100) }))
  else if (h.height && h.contact !== 'overhead') parts.push(t('contactHeight.' + h.height))
  return parts.join(' · ')
}
function chipTitle(h: HitInfo): string {
  const parts = [`${playerOf(h.pid)?.name ?? ''} · ${h.t.toFixed(1)} s`]
  if (!h.inferred && played(h)) parts.push(played(h))
  if (h.flight_ok) {
    parts.push(
      t('rallies.chip3d', {
        contact: metres(h.contact_z),
        apex: metres(h.apex_m),
        net: metres(h.net_clear_m, true),
      }),
    )
  }
  return parts.join('\n')
}
function setOverride(key: string, value: string) {
  const rally = { ...draft.value.rally }
  if (value === '') delete rally[key]
  else rally[key] = Number(value) as -1 | 0 | 1
  draft.value = { ...draft.value, rally }
}

function setHand(pid: number, value: string) {
  const hands = { ...draft.value.hands }
  if (value === '') delete hands[pid]
  else hands[pid] = value as Hand
  draft.value = { ...draft.value, hands }
}
/** "Auto · Right-handed": what the analysis found, while the results were made with no hand chosen for this player */
const autoHand = (pid: number) =>
  saved.value.hands[pid] === undefined && ev.value?.players[pid]?.handed
    ? `${t('rallies.auto')} · ${t('rallies.handed.' + ev.value.players[pid].handed)}`
    : t('rallies.auto')

const SHOT_ORDER = [
  'serve_short',
  'serve_long',
  'serve',
  'smash',
  'half_smash',
  'net_kill',
  'clear',
  'drop',
  'slice',
  'reverse_slice',
  'drive',
  'push',
  'block',
  'lift',
  'net_shot',
  'net_spin',
  'unknown',
] as const
const STROKE_ORDER = ['forehand', 'backhand', 'around_head'] as const
const playersOf = (side: number) => stats.value.players.filter((p) => p.side === side)
const strokeTotal = (pid: number) =>
  Object.values(ev.value?.players[pid]?.by_stroke ?? {}).reduce((a, b) => a + (b ?? 0), 0)

// ------------------------------------------------------------- coaching
const coach = computed(() => stats.value.coach ?? null)
const tx = (o: Text | null | undefined) => (o ? (o[locale.value as 'fr' | 'en'] ?? o.en) : '')
const teamName = (side: number) => stats.value.teams.find((tm) => tm.side === side)?.name ?? ''
/** who an item is about: a player's name, or the pair */
const who = (it: CoachItem) => (it.pid >= 0 ? (playerOf(it.pid)?.name ?? '') : t('coach.pair'))
const playerItems = (pid: number) => {
  const items = coach.value?.players[pid]?.items ?? []
  return [...items].sort((a, b) => (a.kind === b.kind ? b.score - a.score : a.kind === 'tip' ? -1 : 1))
}
// the advice exists per level: the player's estimated one, or the one picked here
type LevelChoice = 'auto' | CoachLevel
const LEVEL_CHOICES: LevelChoice[] = ['auto', 'beginner', 'intermediate', 'advanced']
const LEVEL_KEY = 'nitomatch.coachLevel'
const adviceLevel = ref<LevelChoice>('auto')
try {
  const saved = localStorage.getItem(LEVEL_KEY) as LevelChoice | null
  if (saved && LEVEL_CHOICES.includes(saved)) adviceLevel.value = saved
} catch {
  /* private browsing: the choice is just not remembered */
}
watch(adviceLevel, (v) => {
  try {
    localStorage.setItem(LEVEL_KEY, v)
  } catch {
    /* see above */
  }
})
const adviceOf = (it: CoachItem) => (adviceLevel.value !== 'auto' && it.advice_levels?.[adviceLevel.value]) || it.advice
const hasLevels = computed(() => Object.values(coach.value?.players ?? {}).some((p) => p.level))
const levelOf = (pid: number) => coach.value?.players[pid]?.level
const TEAM_METRICS = ['lifts_share', 'first_lift_share', 'serve_win_share'] as const
const teamMetrics = (metrics: Record<string, number>) =>
  TEAM_METRICS.filter((k) => typeof metrics[k] === 'number').map((k) => ({
    key: k,
    value: fmtMetric(metrics[k], 'pct'),
  }))

type MetricUnit = 'pct' | 'm' | 'cm' | 's' | 'kmh'
type MetricGroup = 'posture' | 'strokes' | 'tactics'
const GROUPS: MetricGroup[] = ['posture', 'strokes', 'tactics']
const METRICS: { key: keyof CoachMetrics; unit: MetricUnit; group: MetricGroup }[] = [
  { key: 'hip_lowering', unit: 'pct', group: 'posture' },
  { key: 'stance_m', unit: 'm', group: 'posture' },
  { key: 'first_step_s', unit: 's', group: 'posture' },
  { key: 'split_step_rate', unit: 'pct', group: 'posture' },
  { key: 'racket_up_rate', unit: 'pct', group: 'posture' },
  { key: 'base_dist_m', unit: 'm', group: 'posture' },
  { key: 'lift_depth_m', unit: 'm', group: 'strokes' },
  { key: 'net_clear_m', unit: 'cm', group: 'strokes' },
  { key: 'serve_clear_m', unit: 'cm', group: 'strokes' },
  { key: 'overhead_contact_m', unit: 'm', group: 'strokes' },
  { key: 'lifts_share', unit: 'pct', group: 'strokes' },
  { key: 'drop_depth_m', unit: 'm', group: 'strokes' },
  { key: 'front_contact_m', unit: 'm', group: 'strokes' },
  { key: 'return_lift_share', unit: 'pct', group: 'tactics' },
  { key: 'high_attack_share', unit: 'pct', group: 'tactics' },
  { key: 'smash_cross_share', unit: 'pct', group: 'tactics' },
  { key: 'serve_depth_m', unit: 'm', group: 'tactics' },
  { key: 'receive_depth_m', unit: 'm', group: 'tactics' },
  { key: 'defence_depth_m', unit: 'm', group: 'tactics' },
  { key: 'front_depth_m', unit: 'm', group: 'tactics' },
]
function fmtMetric(v: number, unit: MetricUnit): string {
  if (unit === 'pct') return n(v, { style: 'percent', maximumFractionDigits: 0 })
  if (unit === 'cm') return v < 0.05 ? '< 5 cm' : `${Math.round(v * 100)} cm`
  if (unit === 's') return `${n(v, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} s`
  if (unit === 'kmh') return `${Math.round(v)} km/h`
  return `${n(v, { minimumFractionDigits: 1, maximumFractionDigits: 2 })} m`
}
const metricsOf = (pid: number, group: MetricGroup) => {
  const m = coach.value?.players[pid]?.metrics ?? {}
  return METRICS.filter((d) => d.group === group && typeof m[d.key] === 'number').map((d) => ({
    ...d,
    value: fmtMetric(m[d.key] as number, d.unit),
  }))
}
</script>

<template>
  <div class="results">
    <MatchTabs
      class="tabs"
      :tabs="tabs.map((k) => ({ id: k, label: t(`job.tabs.${k}`) }))"
      :active="tab"
      @pick="pick"
    />

    <!-- the video, and beside it the rallies: the place where the results are checked and corrected -->
    <ReviewLayout v-show="tab === 'video'" :side="!!ev">
      <template #default>
        <section class="panel hud video-panel">
          <div v-if="drawing" class="stale drawing" role="status">
            <span>
              {{ t('job.drawing') }}
              <small v-if="drawLeft" class="muted">{{ drawLeft }}</small>
              <small v-if="drawNote" class="muted">{{ drawNote }}</small>
            </span>
            <b class="pct">{{ Math.round((drawProgress ?? 0) * 100) }} %</b>
            <button type="button" class="btn sm ghost danger stop" :disabled="cancelling" @click="emit('cancelDraw')">
              {{ cancelling ? t('status.cancelling') : t('job.cancelDraw') }}
            </button>
            <div class="progress thin">
              <div :style="{ width: `${Math.max(2, Math.round((drawProgress ?? 0) * 100))}%` }"></div>
            </div>
          </div>
          <div v-else-if="videoStale" class="stale" role="status">
            <span>{{ t('job.videoStale') }}</span>
            <button type="button" class="btn sm" :disabled="busy" @click="emit('redraw')">
              {{ t('job.redraw')
              }}<template v-if="renderSeconds"> · {{ t('job.redrawAbout', { time: about(renderSeconds) }) }}</template>
            </button>
          </div>
          <slot name="video" />
        </section>
      </template>
      <template #side="{ sideways }">
        <RallyReview
          v-model:draft="draft"
          :stats="stats"
          :saved="saved"
          :changed="changed"
          :editable="editable"
          :now="now"
          :fill="sideways"
          :can-replay="!!loadReplay"
          :busy="busy"
          @seek="emit('seek', $event)"
          @replay="replay"
        >
          <template v-if="editable" #bar>
            <PendingBar
              :count="changed.count"
              :seconds="seconds"
              :running="busy"
              :progress="progress"
              :note="note"
              :error="error"
              :done="done"
              :blocked="drawing ? t('job.afterDraw') : undefined"
              @apply="emit('apply', changed.changes)"
            />
          </template>
        </RallyReview>
      </template>
    </ReviewLayout>

    <section v-if="tab === 'export'" class="stats">
      <slot name="export" />
    </section>

    <section v-if="tab === 'rallies' && stats" class="stats">
      <div v-if="!ev" class="panel muted">{{ t('rallies.noShuttle') }}</div>
      <template v-else>
        <div class="panel hud kpi-row">
          <div class="scorebox">
            <div class="kicker">{{ t('rallies.score') }}</div>
            <div class="score-big">
              <span :style="{ color: teamColor(0) }">{{ ev.score_end[0] }}</span>
              <span class="muted">-</span>
              <span :style="{ color: teamColor(1) }">{{ ev.score_end[1] }}</span>
            </div>
            <div class="small muted">{{ stats.teams[0].name }} · {{ stats.teams[1].name }}</div>
          </div>
          <div>
            <div class="kpi">{{ ev.rally_count }}</div>
            <div class="muted small">{{ t('rallies.rallies') }}</div>
          </div>
          <div>
            <div class="kpi">{{ ev.shots_total }}</div>
            <div class="muted small">{{ t('rallies.shots') }}</div>
          </div>
          <div>
            <div class="kpi">{{ n(ev.avg_shots_per_rally, { maximumFractionDigits: 1 }) }}</div>
            <div class="muted small">{{ t('rallies.avgShots') }}</div>
          </div>
          <div>
            <div class="kpi">{{ ev.longest_rally_shots }}</div>
            <div class="muted small">{{ t('rallies.longest') }}</div>
          </div>
          <div>
            <div class="kpi">{{ pct(ev.shuttle_visible_pct) }}</div>
            <div class="muted small">{{ t('rallies.shuttleSeen') }}</div>
          </div>
          <div v-if="ev.camera" :title="t('rallies.flights3dHint')">
            <div class="kpi">{{ pct(ev.flights_3d_pct) }}</div>
            <div class="muted small">{{ t('rallies.flights3d') }}</div>
          </div>
          <div v-if="ev.camera" :title="t('rallies.landingsHint')">
            <div class="kpi">{{ ev.landings_seen + ev.landings_3d }}</div>
            <div class="muted small">{{ t('rallies.landings', { seen: ev.landings_seen, d3: ev.landings_3d }) }}</div>
          </div>
        </div>

        <div class="panel">
          <div class="row between table-head">
            <h3>{{ t('rallies.table') }}</h3>
          </div>
          <p v-if="editable" class="small muted">{{ t('rallies.applyHint') }}</p>
          <PendingBar
            v-if="editable"
            class="table-bar"
            :count="changed.count"
            :seconds="seconds"
            :running="busy"
            :progress="progress"
            :note="note"
            :error="error"
            :done="done"
            :blocked="drawing ? t('job.afterDraw') : undefined"
            @apply="emit('apply', changed.changes)"
          />
          <div class="table-wrap">
            <table class="rtable">
              <thead>
                <tr>
                  <th>{{ t('rallies.col.n') }}</th>
                  <th>{{ t('rallies.col.time') }}</th>
                  <th>{{ t('rallies.col.shots') }}</th>
                  <th>{{ t('rallies.col.sequence') }}</th>
                  <th>{{ t('rallies.col.winner') }}</th>
                  <th>{{ t('rallies.col.reason') }}</th>
                  <th>{{ t('rallies.col.score') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="r in ev.rallies" :key="r.key">
                  <td class="num">{{ r.index + 1 }}</td>
                  <td>
                    <div class="acts">
                      <button class="btn sm ghost" :title="t('rallies.play')" @click="seek(r.start_t)">
                        ▶ {{ fmtDuration(r.start_t) }}
                      </button>
                      <button v-if="loadReplay" class="btn sm ghost b3d" :title="t('replay.open')" @click="replay(r)">
                        3D
                      </button>
                    </div>
                    <div class="small muted">{{ n(r.duration_s, { maximumFractionDigits: 1 }) }} s</div>
                  </td>
                  <td class="num">{{ r.shots }}</td>
                  <td>
                    <div class="seq">
                      <span
                        v-for="(h, k) in r.hits"
                        :key="k"
                        class="chip"
                        :class="{ inferred: h.inferred, d3: h.flight_ok, reviewed: h.reviewed }"
                        :style="{ '--c': playerOf(h.pid)?.color }"
                        :title="chipTitle(h)"
                      >
                        {{ t('shot.' + h.shot) }}<b v-if="h.speed_kmh">{{ Math.round(h.speed_kmh) }}</b>
                        <small v-if="!h.inferred && played(h)">{{ played(h) }}</small>
                      </span>
                    </div>
                  </td>
                  <td>
                    <span
                      v-if="!editable"
                      class="winner-ro"
                      :style="{ borderLeftColor: r.winner_side >= 0 ? teamColor(r.winner_side) : undefined }"
                    >
                      {{ r.winner_side >= 0 ? stats.teams[r.winner_side].name : t('rallies.none') }}
                    </span>
                    <select
                      v-else
                      class="winner"
                      :value="draft.rally[r.key] ?? ''"
                      :disabled="busy"
                      :style="{ borderLeftColor: r.winner_side >= 0 ? teamColor(r.winner_side) : undefined }"
                      @change="setOverride(r.key, ($event.target as HTMLSelectElement).value)"
                    >
                      <option value="">
                        {{ t('rallies.auto')
                        }}{{
                          r.winner_side >= 0 && draft.rally[r.key] === undefined
                            ? ' · ' + stats.teams[r.winner_side].name
                            : ''
                        }}
                      </option>
                      <option value="0">{{ stats.teams[0].name }}</option>
                      <option value="1">{{ stats.teams[1].name }}</option>
                      <option value="-1">{{ t('rallies.none') }}</option>
                    </select>
                  </td>
                  <td class="small" :class="{ muted: !r.confident }">
                    {{ t('rallies.reason.' + r.reason) }}
                    <span
                      v-if="r.landing_source === '3d' && r.reason !== 'manual'"
                      class="tag3d"
                      :title="t('rallies.land3dHint', { x: r.landing?.[0], y: r.landing?.[1] })"
                      >3D</span
                    >
                  </td>
                  <td class="num score-cell">
                    <span :style="{ color: teamColor(0) }">{{ r.score_after[0] }}</span> -
                    <span :style="{ color: teamColor(1) }">{{ r.score_after[1] }}</span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <h3>{{ t('rallies.perPlayer') }}</h3>
        <PendingBar
          v-if="editable && changed.hands"
          class="table-bar"
          :count="changed.count"
          :seconds="seconds"
          :running="busy"
          :progress="progress"
          :note="note"
          :error="error"
          :done="done"
          :blocked="drawing ? t('job.afterDraw') : undefined"
          @apply="emit('apply', changed.changes)"
        />
        <div class="players">
          <article v-for="p in stats.players" :key="p.pid" class="panel player" :style="{ '--c': p.color }">
            <header>
              <span class="dot" />
              <h3>{{ p.name }}</h3>
              <span class="muted small">{{ p.team }}</span>
              <select
                v-if="editable"
                class="hand"
                :value="draft.hands[p.pid] ?? ''"
                :title="t('rallies.handedHint')"
                :aria-label="t('rallies.handedLabel', { name: p.name })"
                @change="setHand(p.pid, ($event.target as HTMLSelectElement).value)"
              >
                <option value="">{{ autoHand(p.pid) }}</option>
                <option value="right">{{ t('rallies.handed.right') }}</option>
                <option value="left">{{ t('rallies.handed.left') }}</option>
              </select>
              <span v-else-if="ev.players[p.pid].handed" class="muted small" :title="t('rallies.handedHint')">
                · {{ t('rallies.handed.' + ev.players[p.pid].handed) }}
              </span>
            </header>
            <div class="metrics">
              <div>
                <b>{{ ev.players[p.pid].shots }}</b><span>{{ t('rallies.shots') }}</span>
              </div>
              <div>
                <b>{{
                  ev.players[p.pid].smash_max_kmh ? Math.round(ev.players[p.pid].smash_max_kmh) + ' km/h' : '—'
                }}</b><span>{{ t('rallies.smashMax') }}</span>
              </div>
              <div>
                <b>{{
                  ev.players[p.pid].smash_avg_kmh ? Math.round(ev.players[p.pid].smash_avg_kmh) + ' km/h' : '—'
                }}</b><span>{{ t('rallies.smashAvg') }}</span>
              </div>
              <div>
                <b>{{ ev.players[p.pid].points_won }}</b><span>{{ t('rallies.pointsWon') }}</span>
              </div>
              <div>
                <b>{{ ev.players[p.pid].errors }}</b><span>{{ t('rallies.errors') }}</span>
              </div>
              <div v-if="ev.camera" :title="t('rallies.netClearHint')">
                <b>{{ metres(ev.players[p.pid].net_clear_avg_m, true) }}</b><span>{{ t('rallies.netClear') }}</span>
              </div>
              <div v-if="ev.camera" :title="t('rallies.overheadHint')">
                <b>{{ metres(ev.players[p.pid].overhead_contact_avg_m) }}</b><span>{{ t('rallies.overhead') }}</span>
              </div>
            </div>
            <div class="zones">
              <template v-for="s in SHOT_ORDER" :key="s">
                <div v-if="ev.players[p.pid].by_type[s]" class="zone">
                  <span class="small">{{ t('shot.' + s) }}</span>
                  <div class="zbar">
                    <div
                      :style="{
                        width: ((ev.players[p.pid].by_type[s] ?? 0) / Math.max(1, ev.players[p.pid].shots)) * 100 + '%',
                      }"
                    />
                  </div>
                  <span class="small num">{{ ev.players[p.pid].by_type[s] }}</span>
                </div>
              </template>
            </div>
            <template v-if="strokeTotal(p.pid)">
              <div class="kicker strokes-head" :title="t('rallies.strokesHint')">{{ t('rallies.strokes') }}</div>
              <div class="zones">
                <template v-for="s in STROKE_ORDER" :key="s">
                  <div v-if="ev.players[p.pid].by_stroke?.[s]" class="zone">
                    <span class="small">{{ t('stroke.' + s) }}</span>
                    <div class="zbar">
                      <div
                        :style="{ width: ((ev.players[p.pid].by_stroke?.[s] ?? 0) / strokeTotal(p.pid)) * 100 + '%' }"
                      />
                    </div>
                    <span class="small num">{{ ev.players[p.pid].by_stroke?.[s] }}</span>
                  </div>
                </template>
              </div>
            </template>
          </article>
        </div>
        <p class="small muted note">{{ t('rallies.method') }} {{ t('rallies.shotsHint') }}</p>
      </template>
    </section>

    <section v-if="tab === 'stats' && stats" class="stats">
      <div class="teams">
        <div v-for="team in stats.teams" :key="team.side" class="panel hud team">
          <div class="kicker">{{ team.name }}</div>
          <div class="kpis">
            <div>
              <div class="kpi">{{ n(team.distance_m, { maximumFractionDigits: 0 }) }} m</div>
              <div class="muted small">{{ t('stats.teamDistance') }}</div>
            </div>
            <div>
              <div class="kpi">{{ fmtDuration(stats.duration_s) }}</div>
              <div class="muted small">{{ t('stats.duration') }}</div>
            </div>
          </div>
          <div v-if="team.formations_pct" class="formations">
            <div class="small muted">{{ t('stats.formations') }}</div>
            <div class="fbar">
              <div class="fb-a" :style="{ width: `${team.formations_pct.front_back}%` }" />
              <div class="fb-d" :style="{ width: `${team.formations_pct.side_by_side}%` }" />
              <div class="fb-t" :style="{ width: `${team.formations_pct.transition}%` }" />
            </div>
            <ul class="legend small">
              <li><i class="fb-a" />{{ t('stats.front_back') }} · {{ pct(team.formations_pct.front_back) }}</li>
              <li><i class="fb-d" />{{ t('stats.side_by_side') }} · {{ pct(team.formations_pct.side_by_side) }}</li>
              <li><i class="fb-t" />{{ t('stats.transition') }} · {{ pct(team.formations_pct.transition) }}</li>
            </ul>
          </div>
        </div>
      </div>
      <p v-if="stats.mode === 'doubles'" class="small muted note">{{ t('stats.formationHelp') }}</p>

      <div v-for="side in [0, 1]" :key="side" class="players">
        <article v-for="p in playersOf(side)" :key="p.pid" class="panel player" :style="{ '--c': p.color }">
          <header>
            <span class="dot" />
            <h3>{{ p.name }}</h3>
            <span class="muted small">{{ p.team }}</span>
          </header>
          <div class="metrics">
            <div>
              <b>{{ n(p.distance_m, { maximumFractionDigits: 0 }) }} m</b><span>{{ t('stats.distance') }}</span>
            </div>
            <div>
              <b>{{ n(p.max_speed_kmh, { maximumFractionDigits: 1 }) }} km/h</b><span>{{ t('stats.maxSpeed') }}</span>
            </div>
            <div>
              <b>{{ n(p.avg_speed_kmh, { maximumFractionDigits: 1 }) }} km/h</b><span>{{ t('stats.avgSpeed') }}</span>
            </div>
            <div>
              <b>{{ pct(p.time_moving_pct) }}</b><span>{{ t('stats.moving') }}</span>
            </div>
            <div>
              <b>{{ p.sprints }}</b><span>{{ t('stats.sprints') }}</span>
            </div>
            <div>
              <b>{{ Math.round(p.energy_min) }}</b><span>{{ t('stats.energyMin') }}</span>
            </div>
          </div>
          <div class="zones">
            <div class="small muted">{{ t('stats.zones') }}</div>
            <div v-for="z in ['front', 'mid', 'back'] as const" :key="z" class="zone">
              <span class="small">{{ t(`stats.${z}`) }}</span>
              <div class="zbar"><div :style="{ width: `${p.zones[z]}%` }" /></div>
              <span class="small num">{{ pct(p.zones[z]) }}</span>
            </div>
          </div>
          <div>
            <div class="small muted heat-title">{{ t('stats.heatmap') }}</div>
            <CourtHeatmap :heatmap="p.heatmap" :color="p.color" :label="`${t('stats.heatmap')} ${p.name}`" />
          </div>
          <div class="small muted">{{ t('stats.detection') }} : {{ pct(p.detection_rate_pct) }}</div>
        </article>
      </div>
      <p class="small muted note">{{ t('stats.energyNote') }}</p>
    </section>

    <section v-if="tab === 'coach' && stats" class="stats coach">
      <div v-if="!coach" class="panel muted">{{ t('coach.none') }}</div>
      <template v-else>
        <div v-if="hasLevels" class="panel level-bar">
          <label for="coach-level">{{ t('coach.level.label') }}</label>
          <select id="coach-level" v-model="adviceLevel">
            <option v-for="k in LEVEL_CHOICES" :key="k" :value="k">{{ t(`coach.level.${k}`) }}</option>
          </select>
          <span class="small muted">{{ t('coach.level.hint') }}</span>
        </div>
        <!-- per pair: balance of the points, priorities, strengths, game plan -->
        <div class="teams">
          <div
            v-for="team in coach.teams"
            :key="team.side"
            class="panel hud cteam"
            :style="{ '--c': teamColor(team.side) }"
          >
            <div class="kicker">{{ team.name }}</div>
            <div class="balance">
              <div>
                <div class="small muted">{{ t('coach.won') }}</div>
                <ul class="tally">
                  <li>
                    <b>{{ team.won.winner }}</b> {{ t('coach.tally.winners', team.won.winner) }}
                  </li>
                  <li>
                    <b>{{ team.won.unforced_error + team.won.forced_error }}</b>
                    {{ t('coach.tally.oppErrors', team.won.unforced_error + team.won.forced_error) }}
                  </li>
                  <li v-if="team.won.unknown" class="muted">
                    <b>{{ team.won.unknown }}</b> {{ t('coach.tally.unknown', team.won.unknown) }}
                  </li>
                </ul>
              </div>
              <div>
                <div class="small muted">{{ t('coach.lost') }}</div>
                <ul class="tally">
                  <li>
                    <b>{{ team.lost.winner }}</b> {{ t('coach.tally.oppWinners', team.lost.winner) }}
                  </li>
                  <li>
                    <b>{{ team.lost.unforced_error }}</b> {{ t('coach.tally.unforced', team.lost.unforced_error) }}
                  </li>
                  <li>
                    <b>{{ team.lost.forced_error }}</b> {{ t('coach.tally.forced', team.lost.forced_error) }}
                  </li>
                  <li v-if="team.lost.unknown" class="muted">
                    <b>{{ team.lost.unknown }}</b> {{ t('coach.tally.unknown', team.lost.unknown) }}
                  </li>
                </ul>
              </div>
            </div>

            <div v-if="teamMetrics(team.metrics).length" class="metrics">
              <div v-for="m in teamMetrics(team.metrics)" :key="m.key" :title="t(`coach.tmh.${m.key}`)">
                <b>{{ m.value }}</b><span>{{ t(`coach.tm.${m.key}`) }}</span>
              </div>
            </div>

            <h3>{{ t('coach.priorities') }}</h3>
            <ol v-if="team.priorities.length" class="items">
              <li v-for="it in team.priorities" :key="it.id + it.pid" class="item tip">
                <div class="item-head">
                  <span class="who">{{ who(it) }}</span>
                  <b>{{ tx(it.title) }}</b>
                  <span :class="['conf', it.confidence]" :title="t('coach.confHint')">{{
                    t(`coach.conf.${it.confidence}`)
                  }}</span>
                </div>
                <p>{{ tx(it.text) }}</p>
                <p v-if="adviceOf(it)" class="advice">{{ tx(adviceOf(it)) }}</p>
                <div v-if="it.evidence.length" class="ev">
                  <button
                    v-for="s in it.evidence.slice(0, 5)"
                    :key="s"
                    class="seek"
                    :title="t('coach.see')"
                    @click="seek(s)"
                  >
                    ▶ {{ fmtDuration(s) }}
                  </button>
                </div>
              </li>
            </ol>
            <p v-else class="small muted">{{ t('coach.noTips') }}</p>

            <template v-if="team.plan">
              <h3 :title="t('coach.planHint')">{{ t('coach.plan', { team: teamName(1 - team.side) }) }}</h3>
              <ul v-if="team.plan.length" class="items">
                <li v-for="pl in team.plan" :key="pl.kind + pl.id + pl.pid" :class="['item', 'plan', pl.kind]">
                  <div class="item-head">
                    <span class="who">{{ t(`coach.planKind.${pl.kind}`) }}</span>
                    <span :class="['conf', pl.confidence]" :title="t('coach.confHint')">{{
                      t(`coach.conf.${pl.confidence}`)
                    }}</span>
                  </div>
                  <p>{{ tx(pl.text) }}</p>
                  <div v-if="pl.evidence.length" class="ev">
                    <button
                      v-for="s in pl.evidence.slice(0, 4)"
                      :key="s"
                      class="seek"
                      :title="t('coach.see')"
                      @click="seek(s)"
                    >
                      ▶ {{ fmtDuration(s) }}
                    </button>
                  </div>
                </li>
              </ul>
              <p v-else class="small muted">{{ t('coach.planNone') }}</p>
            </template>

            <h3>{{ t('coach.strengths') }}</h3>
            <ul v-if="team.strengths.length" class="items">
              <li v-for="it in team.strengths" :key="it.id + it.pid" class="item good">
                <div class="item-head">
                  <span class="who">{{ who(it) }}</span>
                  <b>{{ tx(it.title) }}</b>
                  <span :class="['conf', it.confidence]" :title="t('coach.confHint')">{{
                    t(`coach.conf.${it.confidence}`)
                  }}</span>
                </div>
                <p>{{ tx(it.text) }}</p>
              </li>
            </ul>
            <p v-else class="small muted">{{ t('coach.noStrengths') }}</p>
          </div>
        </div>

        <!-- why each point was won or lost -->
        <div class="panel">
          <h3>{{ t('coach.points') }}</h3>
          <p class="small muted">{{ t('coach.pointsHint') }}</p>
          <ol class="points">
            <li v-for="pt in coach.points" :key="pt.key" :class="['pt', pt.confidence]">
              <span class="acts">
                <button class="seek" :title="t('coach.see')" @click="seek(pt.start_t)">
                  ▶ {{ fmtDuration(pt.start_t) }}
                </button>
                <button
                  v-if="loadReplay && rallyOf(pt.rally)"
                  class="seek"
                  :title="t('replay.open')"
                  @click="replay(rallyOf(pt.rally)!)"
                >
                  3D
                </button>
              </span>
              <span class="win" :style="{ '--c': teamColor(pt.winner_side) }">{{ teamName(pt.winner_side) }}</span>
              <div class="pt-body">
                <div class="pt-head">
                  {{ tx(pt.headline) }}
                  <span :class="['conf', pt.confidence]" :title="t('coach.confHint')">{{
                    t(`coach.conf.${pt.confidence}`)
                  }}</span>
                </div>
                <ul v-if="pt.causes.length" class="causes">
                  <li v-for="(c, k) in pt.causes" :key="k" :class="{ against: c.against === pt.loser_side }">
                    {{ tx(c.text) }}
                  </li>
                </ul>
              </div>
            </li>
          </ol>
        </div>

        <!-- per player -->
        <div v-for="side in [0, 1]" :key="side" class="players">
          <article v-for="p in playersOf(side)" :key="p.pid" class="panel player" :style="{ '--c': p.color }">
            <header>
              <span class="dot" />
              <h3>{{ p.name }}</h3>
              <span class="muted small">{{ p.team }}</span>
              <span
                v-if="levelOf(p.pid)"
                class="level"
                :title="t(levelOf(p.pid)!.estimated ? 'coach.level.estimatedHint' : 'coach.level.assumedHint')"
              >
                {{
                  t(levelOf(p.pid)!.estimated ? 'coach.level.estimated' : 'coach.level.assumed', {
                    level: t(`coach.level.${levelOf(p.pid)!.value}`),
                  })
                }}
              </span>
            </header>
            <div v-for="g in GROUPS" :key="g">
              <template v-if="metricsOf(p.pid, g).length">
                <div class="small muted group">{{ t(`coach.group.${g}`) }}</div>
                <div class="metrics">
                  <div v-for="m in metricsOf(p.pid, g)" :key="m.key" :title="t(`coach.mh.${m.key}`)">
                    <b>{{ m.value }}</b><span>{{ t(`coach.m.${m.key}`) }}</span>
                  </div>
                </div>
              </template>
            </div>
            <ul v-if="playerItems(p.pid).length" class="items">
              <li v-for="it in playerItems(p.pid)" :key="it.id" :class="['item', it.kind]">
                <div class="item-head">
                  <b>{{ tx(it.title) }}</b>
                  <span :class="['conf', it.confidence]" :title="t('coach.confHint')">{{
                    t(`coach.conf.${it.confidence}`)
                  }}</span>
                </div>
                <p>{{ tx(it.text) }}</p>
                <p v-if="adviceOf(it)" class="advice">{{ tx(adviceOf(it)) }}</p>
                <div v-if="it.evidence.length" class="ev">
                  <button
                    v-for="s in it.evidence.slice(0, 5)"
                    :key="s"
                    class="seek"
                    :title="t('coach.see')"
                    @click="seek(s)"
                  >
                    ▶ {{ fmtDuration(s) }}
                  </button>
                </div>
              </li>
            </ul>
            <p v-else class="small muted">{{ t('coach.noItems') }}</p>
          </article>
        </div>
        <p class="small muted note">{{ t('coach.method') }}</p>
      </template>
    </section>
    <section v-if="tab === 'replay' && loadReplay" class="stats">
      <ReplayPanel v-model:request="replayReq" :stats="stats" :load="loadReplay" />
    </section>
  </div>
</template>

<style scoped>
.tabs {
  margin-bottom: 16px;
}
.video-panel {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 10px;
}
/* the video was drawn before the last corrections */
.stale {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px 12px;
  padding: 8px 12px;
  border-radius: var(--radius);
  border: 1px solid rgba(255, 176, 32, 0.55);
  background: rgba(255, 176, 32, 0.08);
  font-size: 14px;
}
.stale span {
  flex: 1;
  min-width: 200px;
}
/* the video is being drawn again: calmer than the warning, with how far it is */
.stale.drawing {
  border-color: var(--line);
  background: rgba(79, 216, 255, 0.05);
}
.stale.drawing span {
  display: grid;
  gap: 2px;
}
.stale .pct {
  font-variant-numeric: tabular-nums;
  min-width: 48px;
  text-align: right;
}
/* same width whether it says "cancel" or "cancelling": nothing moves under the cursor */
.stale .stop {
  min-width: 120px;
}
.stale .progress {
  flex-basis: 100%;
}
.table-bar {
  margin-bottom: 10px;
}
.chip.reviewed {
  box-shadow: 0 0 0 1px var(--accent-2);
}
.video {
  width: 100%;
  max-height: 76vh;
  background: #000;
  border-radius: var(--radius);
}
.stats {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.teams {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 16px;
}
.team {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.kpis {
  display: flex;
  gap: 28px;
  flex-wrap: wrap;
}
.kpi {
  font-size: 30px;
  font-weight: 700;
}
.fbar {
  display: flex;
  height: 12px;
  border-radius: 99px;
  overflow: hidden;
  background: #0b1520;
  margin: 6px 0;
}
.fb-a {
  background: var(--orange);
}
.fb-d {
  background: var(--accent);
}
.fb-t {
  background: var(--dim);
}
.legend {
  list-style: none;
  padding: 0;
  margin: 0;
  display: grid;
  gap: 2px;
}
.legend i {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-right: 8px;
}
.note {
  margin: 0;
}
.players {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 16px;
}
.player {
  display: flex;
  flex-direction: column;
  gap: 14px;
  border-top: 3px solid var(--c);
}
.player header {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
/* the racket hand, at the end of the player's header */
select.hand {
  width: auto;
  margin-left: auto;
  min-height: 30px;
  padding-top: 3px;
  padding-bottom: 3px;
  font-size: 13px;
}
.dot {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--c);
}
.metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px 10px;
}
.metrics div {
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.metrics b {
  font-size: 19px;
}
.metrics span {
  font-size: 12px;
  color: var(--muted);
}
.zones {
  display: grid;
  gap: 6px;
}
.zone {
  display: grid;
  grid-template-columns: 56px 1fr 48px;
  align-items: center;
  gap: 8px;
}
.zbar {
  height: 8px;
  border-radius: 99px;
  background: #0b1520;
  overflow: hidden;
}
.zbar div {
  height: 100%;
  background: var(--c);
}
.num {
  text-align: right;
}
.heat-title {
  margin-bottom: 6px;
}
/* ------------------------------------------------------------- coaching */
.cteam {
  display: flex;
  flex-direction: column;
  gap: 10px;
  border-top: 3px solid var(--c);
}
.cteam h3 {
  font-size: 15px;
  margin: 6px 0 0;
}
.balance {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.tally {
  list-style: none;
  padding: 0;
  margin: 4px 0 0;
  display: grid;
  gap: 2px;
  font-size: 14px;
}
.tally b {
  display: inline-block;
  min-width: 22px;
  font-size: 17px;
}
.items {
  list-style: none;
  padding: 0;
  margin: 0;
  display: grid;
  gap: 10px;
}
.item {
  border-left: 3px solid var(--line);
  padding: 2px 0 2px 10px;
}
.item.tip {
  border-left-color: var(--orange);
}
.item.good,
.item.plan.use {
  border-left-color: var(--accent-2);
}
.item.plan {
  border-left-color: var(--accent);
}
.level-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  padding: 10px 14px;
}
.level-bar label {
  font-weight: 600;
}
.level-bar select {
  width: auto;
  min-height: 32px;
}
.level-bar span {
  flex: 1;
  min-width: 240px;
}
.level {
  margin-left: auto;
  font-size: 12px;
  font-weight: 600;
  padding: 1px 8px;
  border-radius: 99px;
  border: 1px solid var(--line);
  color: var(--muted);
  white-space: nowrap;
  cursor: help;
}
.item p {
  margin: 3px 0 0;
}
.item-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
}
.who {
  font-size: 12px;
  font-weight: 700;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.advice {
  color: var(--muted);
  font-size: 13.5px;
}
.advice::before {
  content: '→ ';
  color: var(--orange);
}
.conf {
  font-size: 11px;
  font-weight: 600;
  padding: 0 6px;
  border-radius: 3px;
  line-height: 17px;
  border: 1px solid currentColor;
  cursor: help;
  white-space: nowrap;
}
.conf.high {
  color: var(--accent-2);
}
.conf.medium {
  color: var(--accent);
}
.conf.low {
  color: var(--dim);
}
.ev {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-top: 5px;
}
.seek {
  font: inherit;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  padding: 1px 8px;
  border-radius: 99px;
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--text);
  cursor: pointer;
  white-space: nowrap;
}
.seek:hover {
  border-color: var(--accent);
}
.points {
  list-style: none;
  padding: 0;
  margin: 10px 0 0;
  display: grid;
}
.pt {
  display: grid;
  grid-template-columns: auto auto 1fr;
  gap: 4px 10px;
  align-items: start;
  padding: 10px 0;
  border-top: 1px solid rgba(34, 56, 76, 0.6);
}
.pt.low .pt-head {
  color: var(--muted);
}
.win {
  font-size: 12px;
  font-weight: 700;
  padding: 1px 8px;
  border-radius: 3px;
  border: 1px solid var(--c);
  background: color-mix(in srgb, var(--c) 18%, transparent);
  white-space: nowrap;
  line-height: 20px;
}
.pt-head {
  font-weight: 600;
}
.pt-head .conf {
  margin-left: 6px;
  vertical-align: 1px;
}
.causes {
  margin: 4px 0 0;
  padding-left: 18px;
  display: grid;
  gap: 2px;
  font-size: 14px;
  color: var(--muted);
}
.causes li.against {
  color: var(--text);
}
.group {
  margin-bottom: 6px;
}
@media (max-width: 560px) {
  .pt {
    grid-template-columns: auto 1fr;
  }
  .pt-body {
    grid-column: 1 / -1;
  }
}
.kpi-row {
  display: flex;
  flex-wrap: wrap;
  gap: 28px;
  align-items: flex-end;
}
.score-big {
  font-size: 46px;
  font-weight: 700;
  line-height: 1.05;
  display: flex;
  gap: 12px;
}
.table-head h3 {
  font-size: 17px;
}
.table-wrap {
  overflow-x: auto;
  margin-top: 10px;
}
.rtable {
  width: 100%;
  border-collapse: collapse;
  min-width: 760px;
}
.rtable th {
  text-align: left;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  padding: 6px 8px;
  border-bottom: 1px solid var(--line);
}
.rtable td {
  padding: 8px;
  border-bottom: 1px solid rgba(34, 56, 76, 0.6);
  vertical-align: middle;
}
.seq {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  max-width: 620px;
}
.chip {
  display: inline-flex;
  gap: 5px;
  align-items: baseline;
  font-size: 12px;
  padding: 2px 7px;
  border-radius: 99px;
  border: 1px solid var(--c);
  color: var(--text);
  background: color-mix(in srgb, var(--c) 14%, transparent);
  white-space: nowrap;
}
.chip b {
  font-weight: 600;
  color: var(--muted);
}
.chip small {
  font-size: 10.5px;
  color: var(--muted);
}
.strokes-head {
  margin-top: 10px;
}
.chip.inferred {
  border-style: dashed;
  opacity: 0.6;
}
.chip.d3 {
  box-shadow: inset 0 -2px 0 rgba(79, 216, 255, 0.55);
}
.tag3d {
  display: inline-block;
  margin-left: 4px;
  padding: 0 5px;
  border: 1px solid var(--accent);
  border-radius: 3px;
  color: var(--accent);
  font-size: 11px;
  font-weight: 700;
  line-height: 16px;
  cursor: help;
}
select.winner {
  width: auto;
  min-width: 130px;
  min-height: 32px;
  border-left-width: 3px;
}
.score-cell {
  font-weight: 700;
  white-space: nowrap;
}
@media (max-width: 480px) {
  .metrics {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.acts {
  display: inline-flex;
  gap: 4px;
  align-items: center;
}
.b3d {
  color: var(--accent);
  font-weight: 700;
}
.winner-ro {
  display: inline-block;
  padding: 4px 10px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--line);
  border-radius: var(--radius);
  white-space: nowrap;
}
</style>
