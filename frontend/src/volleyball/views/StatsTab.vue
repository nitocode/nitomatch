<script setup lang="ts">
// The statistics of a match, laid out like an official match sheet: the score set by set, then team against
// team, line by line (points, serve, reception, attack, block and defence, rhythm, physical), the attack by zone
// and where the setter sends the ball, the rallies by length, the players one by one, where they stood (heat
// map) and where the serves and attacks went. A figure that was not computed is a dash.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import CourtPlan from '../components/CourtPlan.vue'
import ResultsGate from '../components/ResultsGate.vue'
import {
  ralliesOf,
  TEAMS,
  touchesOf,
  ZONES,
  type MatchInfo,
  type PlayerResult,
  type Rate,
  type Team,
  type TeamStats,
  type Touch,
  type Zone,
} from '../lib/api'
import {
  DASH,
  efficiency,
  kmh,
  metres,
  number,
  percent,
  playerLabel,
  seconds,
  teamColour,
  teamName,
  teamsOf,
} from '../lib/format'
import { useResults } from '../lib/results'

defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t } = useI18n()
const doc = useResults().doc
const teams = computed(() => teamsOf(doc.value))
const statsOf = (team: Team): TeamStats | null => doc.value?.teams.find((x) => x.id === team)?.stats ?? null
const court = computed(() => doc.value?.match.court ?? null)
const length = computed(() => court.value?.length ?? 18)
const width = computed(() => court.value?.width ?? 9)

// ---- the score and the match in a few figures --------------------------------------------------------------
const score = computed(() => doc.value?.match.score ?? null)
const played = computed(() => ralliesOf(doc.value).filter((r) => !r.ignored))
const longest = computed(() => played.value.reduce((best, r) => Math.max(best, r.duration_s), 0) || null)
const mean = computed(() =>
  played.value.length ? played.value.reduce((sum, r) => sum + r.duration_s, 0) / played.value.length : null,
)
const ballSeen = computed(() => doc.value?.match.ball?.tracked ?? null)

// ---- the sheet: team against team ---------------------------------------------------------------------------
type Better = 'high' | 'low' | null
interface Line {
  key: string
  a: string
  b: string
  aSub?: string
  bSub?: string
  best: Team | null
  /** A's share of the two values, for the bar under the line */
  share: number | null
}
const best = (a: number | null | undefined, b: number | null | undefined, better: Better): Team | null => {
  if (better == null || a == null || b == null || a === b) return null
  return a > b === (better === 'high') ? 'A' : 'B'
}
const shareOf = (a: number | null | undefined, b: number | null | undefined) =>
  a == null || b == null || a < 0 || b < 0 || a + b <= 0 ? null : a / (a + b)

const sheet = computed(() => {
  const A = statsOf('A')
  const B = statsOf('B')
  if (!A || !B) return []
  type Get = (s: TeamStats) => number | null | undefined
  const line = (key: string, get: Get, show: (v: number | null | undefined) => string, better: Better): Line => ({
    key,
    a: show(get(A)),
    b: show(get(B)),
    best: best(get(A), get(B), better),
    share: shareOf(get(A), get(B)),
  })
  const count = (key: string, get: Get, better: Better = 'high') => line(key, get, (v) => number(v), better)
  const share = (key: string, get: Get, better: Better = 'high') => line(key, get, percent, better)
  const rate = (key: string, get: (s: TeamStats) => Rate | null | undefined): Line => {
    const sub = (r: Rate | null | undefined) => (r && r.total ? `${r.won}/${r.total}` : '')
    return {
      key,
      a: percent(get(A)?.rate),
      b: percent(get(B)?.rate),
      aSub: sub(get(A)),
      bSub: sub(get(B)),
      best: best(get(A)?.rate, get(B)?.rate, 'high'),
      share: shareOf(get(A)?.rate, get(B)?.rate),
    }
  }
  return [
    {
      key: 'points',
      lines: [
        count('points', (s) => s.points),
        count('pointsServing', (s) => s.points_serving),
        count('pointsReceiving', (s) => s.points_receiving),
        count('opponentErrors', (s) => s.opponent_errors),
        rate('sideOut', (s) => s.side_out),
        rate('breakPoint', (s) => s.break_point),
        count('run', (s) => s.runs?.longest),
      ],
    },
    {
      key: 'serve',
      lines: [
        count('serves', (s) => s.serve.total, null),
        count('aces', (s) => s.serve.aces),
        count('serveErrors', (s) => s.serve.errors, 'low'),
        share('aceRate', (s) => s.serve.ace_rate),
        share('serveErrorRate', (s) => s.serve.error_rate, 'low'),
        line('serveSpeed', (s) => s.serve.speed_kmh, kmh, null),
        line('serveTopSpeed', (s) => s.serve.top_speed_kmh, kmh, null),
      ],
    },
    {
      key: 'reception',
      lines: [
        count('receptions', (s) => s.reception.total, null),
        count('receptionGood', (s) => s.reception.good),
        share('receptionGoodRate', (s) => s.reception.good_rate),
        count('receptionErrors', (s) => s.reception.errors, 'low'),
      ],
    },
    {
      key: 'attack',
      lines: [
        count('attacks', (s) => s.attack.total, null),
        count('kills', (s) => s.attack.kills),
        count('attackErrors', (s) => s.attack.errors, 'low'),
        count('attacksBlocked', (s) => s.attack.blocked, 'low'),
        share('killRate', (s) => s.attack.kill_rate),
        line('efficiency', (s) => s.attack.efficiency, efficiency, 'high'),
        rate('firstBall', (s) => s.attack.first_ball),
        rate('transition', (s) => s.attack.transition),
        line('attackSpeed', (s) => s.attack.speed_kmh, kmh, null),
        line('attackTopSpeed', (s) => s.attack.top_speed_kmh, kmh, null),
      ],
    },
    {
      key: 'defence',
      lines: [
        count('blockPoints', (s) => s.block.points),
        count('blockTouches', (s) => s.block.touches),
        count('blocks', (s) => s.block.total, null),
        count('digs', (s) => s.dig.total),
        count('sets', (s) => s.set.total, null),
        count('freeBalls', (s) => s.free_balls, 'low'),
      ],
    },
    {
      key: 'rhythm',
      lines: [
        count('errors', (s) => s.errors, 'low'),
        line(
          'touchesPerRally',
          (s) => s.touches_per_rally,
          (v) => number(v, 1),
          null,
        ),
        line(
          'distance',
          (s) => s.distance_m,
          (v) => metres(v, 0),
          null,
        ),
        count('jumps', (s) => s.jumps, null),
      ],
    },
  ]
})

// ---- attack by zone, where the sets go ----------------------------------------------------------------------
const zones = computed(() =>
  TEAMS.map((team) => {
    const stats = statsOf(team)
    const total = stats?.attack.total || 0
    const sets = stats?.set.distribution || null
    // the distribution is read as counts or as shares: what matters is each zone's part of the whole
    const setsSum = sets ? ZONES.reduce((sum, z) => sum + (sets[z] || 0), 0) : 0
    return {
      team,
      zones: Object.fromEntries(
        ZONES.map((z) => {
          const own = stats?.attack.by_zone?.[z] ?? null
          return [
            z,
            {
              attack: own,
              part: own && total ? own.total / total : null,
              sets: sets && setsSum ? (sets[z] || 0) / setsSum : null,
            },
          ]
        }),
      ) as Record<
        Zone,
        { attack: TeamStats['attack']['by_zone'][Zone] | null; part: number | null; sets: number | null }
      >,
    }
  }),
)

// ---- the rallies by length (the bands come from the results' definitions) ----------------------------------
const definition = (key: string): number | null => {
  const v = doc.value?.definitions?.[key]
  return typeof v === 'number' ? v : null
}
const bands = computed(() => {
  const short = definition('rally_short_s')
  const long = definition('rally_long_s')
  const label = {
    short: short != null ? t('volleyball.stats.band.under', { s: number(short) }) : t('volleyball.stats.band.short'),
    medium:
      short != null && long != null
        ? t('volleyball.stats.band.between', { a: number(short), b: number(long) })
        : t('volleyball.stats.band.medium'),
    long: long != null ? t('volleyball.stats.band.over', { s: number(long) }) : t('volleyball.stats.band.long'),
  }
  return (['short', 'medium', 'long'] as const).map((key) => ({
    key,
    label: label[key],
    A: statsOf('A')?.rallies?.[key] ?? null,
    B: statsOf('B')?.rallies?.[key] ?? null,
  }))
})
const won = (r: Rate | null) => (r ? `${r.won} · ${percent(r.rate)}` : DASH)

// ---- the players --------------------------------------------------------------------------------------------
const roster = computed(() =>
  TEAMS.map((team) => ({ team, players: (doc.value?.players || []).filter((p) => p.team === team) })).filter(
    (g) => g.players.length,
  ),
)

// ---- heat map -----------------------------------------------------------------------------------------------
const heatOf = ref('team:A')
type Heat = { cell: number; cells: { x: number; y: number; v: number }[] }
function teamHeat(players: PlayerResult[]): PlayerResult['heatmap'] {
  const withMap = players.filter((p) => p.heatmap && p.heatmap.share.length)
  const first = withMap[0]?.heatmap
  if (!first) return null
  const rows = first.share.length
  const cols = first.share[0]?.length || 0
  const sum = Array.from({ length: rows }, () => new Array<number>(cols).fill(0))
  let weight = 0
  for (const p of withMap) {
    const map = p.heatmap
    if (!map || map.share.length !== rows || (map.share[0]?.length || 0) !== cols) continue
    const w = p.seen_s || 1
    weight += w
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) sum[r][c] += (map.share[r][c] || 0) * w
  }
  if (!weight) return null
  return { cell_m: first.cell_m, share: sum.map((row) => row.map((v) => v / weight)) }
}
const heat = computed<Heat | null>(() => {
  const all = doc.value?.players || []
  const map = heatOf.value.startsWith('team:')
    ? teamHeat(all.filter((p) => p.team === heatOf.value.slice(5)))
    : (all.find((p) => p.id === heatOf.value)?.heatmap ?? null)
  if (!map) return null
  let top = 0
  for (const row of map.share) for (const v of row) top = Math.max(top, v || 0)
  if (!top) return null
  const cells: Heat['cells'] = []
  // rows go along the court, values across it
  map.share.forEach((row, r) =>
    row.forEach((v, c) => {
      if (v > top * 0.02) cells.push({ x: r * map.cell_m, y: c * map.cell_m, v: Math.sqrt(v / top) })
    }),
  )
  return { cell: map.cell_m, cells }
})
const heatColour = computed(() => {
  const subject = heatOf.value.startsWith('team:')
    ? (heatOf.value.slice(5) as Team)
    : (doc.value?.players.find((p) => p.id === heatOf.value)?.team ?? null)
  return teamColour(teams.value, subject)
})

// ---- where the serves and the attacks went ------------------------------------------------------------------
const landKind = ref<'serve' | 'attack'>('serve')
const landTeam = ref<Team>('A')
const landPlayer = ref('')
const RESULTS = ['point', 'continue', 'blocked', 'error'] as const
type Outcome = (typeof RESULTS)[number]
const COLOUR: Record<Outcome, string> = { point: '#5cf2a6', continue: '#e8eef4', blocked: '#ffb547', error: '#ff5a5f' }
const landings = computed(() => {
  const L = length.value
  const W = width.value
  const out: { from: [number, number] | null; to: [number, number]; result: Outcome; t: number }[] = []
  for (const x of touchesOf(doc.value) as Touch[]) {
    if (x.kind !== landKind.value || x.team !== landTeam.value || !x.to) continue
    if (landPlayer.value && x.player !== landPlayer.value) continue
    // drawn as if the team always played from the left end, whatever the end it was on
    const fromRight = x.y != null ? x.y > L / 2 : x.to.y < L / 2
    const turn = (px: number, py: number): [number, number] => (fromRight ? [L - py, W - px] : [py, px])
    out.push({
      from: x.x != null && x.y != null ? turn(x.x, x.y) : null,
      to: turn(x.to.x, x.to.y),
      result: x.result || 'continue',
      t: x.t,
    })
  }
  return out
})
const landCount = (result: Outcome) => landings.value.filter((x) => x.result === result).length
const landPlayers = computed(() => (doc.value?.players || []).filter((p) => p.team === landTeam.value))
</script>

<template>
  <ResultsGate :match="match" :info="info">
    <div v-if="doc" class="stack big">
      <p v-if="!played.length" class="notice warn">{{ t('volleyball.stats.noRallies') }}</p>

      <!-- the score -->
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.stats.score') }}</h2>
            <small>{{ t('volleyball.stats.scoreHelp') }}</small>
          </div>
        </header>
        <div class="table-wrap">
          <table class="board">
            <thead>
              <tr>
                <th></th>
                <th v-for="(_, k) in score?.sets || []" :key="k" class="num">
                  {{ t('volleyball.stats.set', { n: k + 1 }) }}
                </th>
                <th class="num">{{ t('volleyball.stats.setsWon') }}</th>
                <th class="num">{{ t('volleyball.stats.pointsWon') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="team in TEAMS" :key="team">
                <td>
                  <i class="dot" :style="{ background: teamColour(teams, team) }"></i>
                  <b>{{ teamName(teams, team) }}</b>
                </td>
                <td v-for="(set, k) in score?.sets || []" :key="k" class="num">{{ number(set[team]) }}</td>
                <td class="num big">{{ number(score?.sets_won?.[team]) }}</td>
                <td class="num big">{{ number(score?.points?.[team]) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="figures">
          <div>
            <b>{{ number(played.length) }}</b><small>{{ t('volleyball.stats.rallies') }}</small>
          </div>
          <div>
            <b>{{ seconds(mean) }}</b><small>{{ t('volleyball.stats.meanRally') }}</small>
          </div>
          <div>
            <b>{{ seconds(longest) }}</b><small>{{ t('volleyball.stats.longestRally') }}</small>
          </div>
          <div>
            <b>{{ percent(ballSeen) }}</b><small>{{ t('volleyball.stats.ballSeen') }}</small>
          </div>
        </div>
        <p v-if="ballSeen != null && ballSeen < 0.5" class="notice warn">{{ t('volleyball.stats.ballLow') }}</p>
      </section>

      <!-- team against team -->
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.stats.sheet') }}</h2>
            <small>{{ t('volleyball.stats.sheetHelp') }}</small>
          </div>
        </header>
        <p v-if="!sheet.length" class="muted">{{ t('volleyball.stats.none') }}</p>
        <div v-else class="sheet">
          <div class="sheet-head">
            <b :style="{ color: teamColour(teams, 'A') }">{{ teamName(teams, 'A') }}</b>
            <span></span>
            <b :style="{ color: teamColour(teams, 'B') }">{{ teamName(teams, 'B') }}</b>
          </div>
          <template v-for="section in sheet" :key="section.key">
            <h3>{{ t(`volleyball.stats.section.${section.key}`) }}</h3>
            <div v-for="line in section.lines" :key="line.key" class="sheet-line">
              <span class="value" :class="{ best: line.best === 'A' }">
                <small v-if="line.aSub">{{ line.aSub }}</small> {{ line.a }}
              </span>
              <span class="what">
                {{ t(`volleyball.stats.line.${line.key}`) }}
                <span v-if="line.share != null" class="bar" aria-hidden="true">
                  <i :style="{ width: line.share * 100 + '%', background: teamColour(teams, 'A') }"></i>
                  <i :style="{ width: (1 - line.share) * 100 + '%', background: teamColour(teams, 'B') }"></i>
                </span>
              </span>
              <span class="value" :class="{ best: line.best === 'B' }">
                {{ line.b }} <small v-if="line.bSub">{{ line.bSub }}</small>
              </span>
            </div>
          </template>
        </div>
        <details class="how">
          <summary>{{ t('volleyball.stats.how') }}</summary>
          <ul>
            <li v-for="k in ['sideOut', 'breakPoint', 'efficiency', 'receptionGood', 'firstBall', 'freeBall']" :key="k">
              {{ t(`volleyball.stats.definition.${k}`) }}
            </li>
          </ul>
        </details>
      </section>

      <!-- attack by zone -->
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.stats.zones') }}</h2>
            <small>{{ t('volleyball.stats.zonesHelp') }}</small>
          </div>
        </header>
        <div class="two">
          <div v-for="z in zones" :key="z.team" class="stack">
            <b :style="{ color: teamColour(teams, z.team) }">{{ teamName(teams, z.team) }}</b>
            <div class="zones">
              <div class="net-bar">{{ t('volleyball.stats.net') }}</div>
              <div
                v-for="zone in ZONES"
                :key="zone"
                class="zone"
                :class="zone"
                :style="{ '--part': z.zones[zone].part ?? 0, '--colour': teamColour(teams, z.team) }"
              >
                <small>{{ t(`volleyball.stats.zone.${zone}`) }}</small>
                <b>{{ efficiency(z.zones[zone].attack?.efficiency) }}</b>
                <small>
                  {{ t('volleyball.stats.zoneAttacks', z.zones[zone].attack?.total ?? 0) }} ·
                  {{ t('volleyball.stats.zoneKills', z.zones[zone].attack?.kills ?? 0) }}
                </small>
                <small>{{ t('volleyball.stats.zoneSets', { pct: percent(z.zones[zone].sets) }) }}</small>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- the rallies by length -->
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.stats.lengths') }}</h2>
            <small>{{ t('volleyball.stats.lengthsHelp') }}</small>
          </div>
        </header>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{{ t('volleyball.stats.rallyLength') }}</th>
                <th class="num">{{ t('volleyball.stats.played') }}</th>
                <th v-for="team in TEAMS" :key="team" class="num">
                  {{ t('volleyball.stats.wonBy', { team: teamName(teams, team) }) }}
                </th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="band in bands" :key="band.key">
                <td>{{ band.label }}</td>
                <td class="num">{{ number(band.A?.total ?? band.B?.total) }}</td>
                <td class="num">{{ won(band.A) }}</td>
                <td class="num">{{ won(band.B) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <!-- the players -->
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('volleyball.stats.players') }}</h2>
            <small>{{ t('volleyball.stats.playersHelp') }}</small>
          </div>
        </header>
        <p v-if="!roster.length" class="muted">{{ t('volleyball.stats.noPlayers') }}</p>
        <div v-else class="table-wrap">
          <table class="players">
            <thead>
              <tr class="groups">
                <th></th>
                <th></th>
                <th colspan="3">{{ t('volleyball.stats.section.serve') }}</th>
                <th colspan="2">{{ t('volleyball.stats.section.reception') }}</th>
                <th colspan="5">{{ t('volleyball.stats.section.attack') }}</th>
                <th colspan="4">{{ t('volleyball.stats.col.other') }}</th>
                <th colspan="4">{{ t('volleyball.stats.col.physical') }}</th>
              </tr>
              <tr>
                <th>{{ t('volleyball.stats.col.player') }}</th>
                <th class="num" :title="t('volleyball.stats.tip.points')">{{ t('volleyball.stats.col.points') }}</th>
                <th class="num edge">{{ t('volleyball.stats.col.total') }}</th>
                <th class="num">{{ t('volleyball.stats.col.aces') }}</th>
                <th class="num">{{ t('volleyball.stats.col.errors') }}</th>
                <th class="num edge">{{ t('volleyball.stats.col.total') }}</th>
                <th class="num">{{ t('volleyball.stats.col.errors') }}</th>
                <th class="num edge">{{ t('volleyball.stats.col.total') }}</th>
                <th class="num">{{ t('volleyball.stats.col.kills') }}</th>
                <th class="num">{{ t('volleyball.stats.col.errors') }}</th>
                <th class="num" :title="t('volleyball.stats.tip.blocked')">{{ t('volleyball.stats.col.blocked') }}</th>
                <th class="num" :title="t('volleyball.stats.definition.efficiency')">
                  {{ t('volleyball.stats.col.efficiency') }}
                </th>
                <th class="num edge" :title="t('volleyball.stats.tip.blocks')">
                  {{ t('volleyball.stats.col.blocks') }}
                </th>
                <th class="num">{{ t('volleyball.stats.col.digs') }}</th>
                <th class="num">{{ t('volleyball.stats.col.sets') }}</th>
                <th class="num" :title="t('volleyball.stats.tip.errors')">{{ t('volleyball.stats.col.faults') }}</th>
                <th class="num edge">{{ t('volleyball.stats.col.distance') }}</th>
                <th class="num">{{ t('volleyball.stats.col.topSpeed') }}</th>
                <th class="num">{{ t('volleyball.stats.col.jumps') }}</th>
                <th class="num">{{ t('volleyball.stats.col.jumpHeight') }}</th>
              </tr>
            </thead>
            <tbody v-for="group in roster" :key="group.team">
              <tr class="team-row">
                <td colspan="20">
                  <i class="dot" :style="{ background: teamColour(teams, group.team) }"></i>
                  {{ teamName(teams, group.team) }}
                </td>
              </tr>
              <tr v-for="p in group.players" :key="p.id">
                <td>
                  <b>{{ playerLabel(p) }}</b>
                  <small v-if="playerLabel(p) !== p.id"> {{ p.id }}</small>
                  <small v-if="p.role === 'libero'"> · {{ t('volleyball.stats.libero') }}</small>
                </td>
                <td class="num strong">{{ number(p.stats.points) }}</td>
                <td class="num edge">{{ number(p.stats.serve?.total) }}</td>
                <td class="num">{{ number(p.stats.serve?.aces) }}</td>
                <td class="num">{{ number(p.stats.serve?.errors) }}</td>
                <td class="num edge">{{ number(p.stats.reception?.total) }}</td>
                <td class="num">{{ number(p.stats.reception?.errors) }}</td>
                <td class="num edge">{{ number(p.stats.attack?.total) }}</td>
                <td class="num">{{ number(p.stats.attack?.kills) }}</td>
                <td class="num">{{ number(p.stats.attack?.errors) }}</td>
                <td class="num">{{ number(p.stats.attack?.blocked) }}</td>
                <td class="num">{{ efficiency(p.stats.attack?.efficiency) }}</td>
                <td class="num edge">{{ number(p.stats.blocks) }}</td>
                <td class="num">{{ number(p.stats.touches?.dig) }}</td>
                <td class="num">{{ number(p.stats.touches?.set) }}</td>
                <td class="num">{{ number(p.stats.errors) }}</td>
                <td class="num edge">{{ metres(p.stats.distance_m, 0) }}</td>
                <td class="num">{{ kmh(p.stats.top_speed_kmh) }}</td>
                <td class="num">{{ number(p.stats.jumps) }}</td>
                <td class="num">{{ metres(p.stats.jump_height_m, 2) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <div class="maps">
        <!-- heat map -->
        <section class="panel">
          <header>
            <div class="stack tight">
              <h2>{{ t('volleyball.stats.heat') }}</h2>
              <small>{{ t('volleyball.stats.heatHelp') }}</small>
            </div>
            <select v-model="heatOf" class="pick" :aria-label="t('volleyball.stats.heatOf')">
              <option v-for="team in TEAMS" :key="team" :value="`team:${team}`">{{ teamName(teams, team) }}</option>
              <optgroup v-for="group in roster" :key="group.team" :label="teamName(teams, group.team)">
                <option v-for="p in group.players" :key="p.id" :value="p.id">{{ playerLabel(p) }}</option>
              </optgroup>
            </select>
          </header>
          <CourtPlan
            :length="length"
            :width="width"
            :attack="court ? court.attack_line : 3"
            :margin="2"
            :ends="{
              A: { name: teamName(teams, 'A'), color: teamColour(teams, 'A') },
              B: { name: teamName(teams, 'B'), color: teamColour(teams, 'B') },
            }"
          >
            <g v-if="heat">
              <rect
                v-for="(c, k) in heat.cells"
                :key="k"
                :x="c.x"
                :y="c.y"
                :width="heat.cell"
                :height="heat.cell"
                :fill="heatColour"
                :fill-opacity="0.12 + 0.78 * c.v"
              />
            </g>
          </CourtPlan>
          <p v-if="!heat" class="muted small">{{ t('volleyball.stats.noHeat') }}</p>
        </section>

        <!-- where the serves and the attacks went -->
        <section class="panel">
          <header>
            <div class="stack tight">
              <h2>{{ t('volleyball.stats.landings') }}</h2>
              <small>{{ t('volleyball.stats.landingsHelp') }}</small>
            </div>
          </header>
          <div class="row">
            <div class="seg sm">
              <button type="button" :class="{ on: landKind === 'serve' }" @click="landKind = 'serve'">
                {{ t('volleyball.stats.landServes') }}
              </button>
              <button type="button" :class="{ on: landKind === 'attack' }" @click="landKind = 'attack'">
                {{ t('volleyball.stats.landAttacks') }}
              </button>
            </div>
            <div class="seg sm">
              <button
                v-for="team in TEAMS"
                :key="team"
                type="button"
                :class="{ on: landTeam === team }"
                @click="((landTeam = team), (landPlayer = ''))"
              >
                {{ teamName(teams, team) }}
              </button>
            </div>
            <select v-model="landPlayer" class="pick" :aria-label="t('volleyball.stats.col.player')">
              <option value="">{{ t('volleyball.stats.everyone') }}</option>
              <option v-for="p in landPlayers" :key="p.id" :value="p.id">{{ playerLabel(p) }}</option>
            </select>
          </div>
          <CourtPlan :length="length" :width="width" :attack="court ? court.attack_line : 3" :margin="2">
            <g class="landings">
              <template v-for="x in landings" :key="'l' + x.t">
                <line
                  v-if="x.from"
                  :x1="x.from[0]"
                  :y1="x.from[1]"
                  :x2="x.to[0]"
                  :y2="x.to[1]"
                  :stroke="COLOUR[x.result]"
                />
              </template>
              <circle
                v-for="x in landings"
                :key="'c' + x.t"
                :cx="x.to[0]"
                :cy="x.to[1]"
                :r="x.result === 'continue' ? 0.16 : 0.24"
                :fill="COLOUR[x.result]"
              />
            </g>
          </CourtPlan>
          <div class="row legend">
            <span v-for="result in RESULTS" :key="result" class="small">
              <i class="dot" :style="{ background: COLOUR[result] }"></i>
              {{ t(`volleyball.stats.result.${result}`) }} · {{ landCount(result) }}
            </span>
          </div>
          <p v-if="!landings.length" class="muted small">{{ t('volleyball.stats.noLandings') }}</p>
        </section>
      </div>
    </div>
  </ResultsGate>
</template>

<style scoped>
.board td:first-child {
  display: flex;
  align-items: center;
  gap: 8px;
}
.board .big {
  font-size: 18px;
  font-weight: 700;
}
.sheet {
  display: grid;
  gap: 2px;
  max-width: 760px;
  width: 100%;
  margin: 0 auto;
}
.sheet-head,
.sheet-line {
  display: grid;
  grid-template-columns: minmax(90px, 1fr) minmax(150px, 1.4fr) minmax(90px, 1fr);
  gap: 12px;
  align-items: center;
}
.sheet-head {
  position: sticky;
  top: 60px;
  background: var(--panel);
  padding: 6px 0;
  z-index: 1;
}
.sheet-head b:first-child,
.sheet-line .value:first-child {
  text-align: right;
}
.sheet h3 {
  margin: 12px 0 2px;
  text-align: center;
  font-size: 12px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  border-bottom: 1px solid var(--line);
  padding-bottom: 4px;
}
.sheet-line {
  padding: 4px 0;
  font-size: 14px;
}
.sheet-line .value {
  font-variant-numeric: tabular-nums;
  font-size: 16px;
  color: var(--muted);
}
.sheet-line .value.best {
  color: var(--text);
  font-weight: 700;
}
.sheet-line .what {
  text-align: center;
  display: grid;
  gap: 3px;
  color: var(--text);
}
.bar {
  display: flex;
  gap: 2px;
  height: 3px;
  opacity: 0.75;
}
.bar i {
  display: block;
  border-radius: 2px;
}
.how summary {
  cursor: pointer;
  color: var(--accent);
  font-size: 14px;
  font-weight: 600;
}
.how ul {
  margin: 8px 0 0;
  padding-left: 18px;
  display: grid;
  gap: 4px;
  font-size: 14px;
  color: var(--muted);
}
.zones {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
}
.net-bar {
  grid-column: 1 / -1;
  text-align: center;
  font-size: 11px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  border-bottom: 3px dashed var(--line);
  padding-bottom: 2px;
}
.zone {
  position: relative;
  display: grid;
  gap: 1px;
  justify-items: center;
  text-align: center;
  padding: 10px 6px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  overflow: hidden;
}
.zone::before {
  content: '';
  position: absolute;
  inset: 0;
  background: var(--colour);
  opacity: calc(0.05 + var(--part) * 0.4);
}
.zone > * {
  position: relative;
}
.zone.back {
  grid-column: 1 / -1;
}
.zone b {
  font-size: 18px;
  font-variant-numeric: tabular-nums;
}
.players .groups th {
  text-align: center;
  border-bottom: 0;
  padding-bottom: 0;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 11px;
}
.players .edge {
  border-left: 1px solid var(--line);
}
.players .team-row td {
  font-weight: 700;
  background: rgba(255, 255, 255, 0.03);
}
.players .team-row .dot {
  margin-right: 6px;
}
.players .strong {
  font-weight: 700;
}
.maps {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
  align-items: start;
}
.pick {
  width: auto;
  max-width: 220px;
  min-height: 32px;
}
.landings line {
  stroke-width: 0.05;
  opacity: 0.45;
}
.landings circle {
  stroke: #04121c;
  stroke-width: 0.04;
}
.legend {
  gap: 6px 16px;
}
.legend .dot {
  margin-right: 4px;
}
</style>
