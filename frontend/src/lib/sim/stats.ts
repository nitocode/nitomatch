/**
 * Results of the demo: a stats.json shaped like the backend's (lib/api Stats), computed from
 * the synthetic match, so the demo shows the real result tabs. Coaching texts are samples.
 */
import type { CoachItem, CoachLevel, CoachPlan, CoachPoint, HitInfo, RallyInfo, Shot, Stats, Text } from '../api'
import { bump, COURT, playerPos, progress, rng, SAMPLE, type Match, type V2 } from './match'
import { reasonOf } from './hud'

const FPS = 30
/** sim (x along, y across) -> court (x across, y along), keeping left and right */
export const toCourt = ([x, y]: V2 | [number, number, number]): [number, number] => [COURT.W - y, x]

const DEPTH = { front: 2.2, back: 4.6 }
const HEAT = { x0: -1, y0: -2, cell: 0.5, nx: 16, ny: 35 }

function percentile(a: number[], p: number) {
  if (!a.length) return 0
  const s = [...a].sort((x, y) => x - y)
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]
}
const r1 = (v: number) => Math.round(v * 10) / 10
const r2 = (v: number) => Math.round(v * 100) / 100

const contactOf = (z: number) => (z > 1.8 ? 'overhead' : z > 0.9 ? 'body' : 'low')

export function simStats(m: Match, names: string[], teams: [string, string], colors: string[]): Stats {
  const rand = rng(99)
  const n = Math.round(m.duration * FPS)
  // ---------------------------------------------------------------- players
  const players = m.players.map((pl, pid) => {
    const speeds: number[] = []
    const zones = { front: 0, mid: 0, back: 0 }
    const heat = Array.from({ length: HEAT.nx }, () => new Array(HEAT.ny).fill(0))
    const track: [number, number, number, number][] = []
    let sprints = 0
    let prevSprint = false
    for (let i = 0; i < pl.speed.length; i++) {
      const t = i * SAMPLE
      const v = pl.speed[i]
      speeds.push(v)
      const [cx, cy] = toCourt(playerPos(pl, t))
      const d = Math.abs(cy - COURT.NET)
      if (d < DEPTH.front) zones.front++
      else if (d <= DEPTH.back) zones.mid++
      else zones.back++
      const hx = Math.floor((cx - HEAT.x0) / HEAT.cell)
      const hy = Math.floor((cy - HEAT.y0) / HEAT.cell)
      if (hx >= 0 && hx < HEAT.nx && hy >= 0 && hy < HEAT.ny) heat[hx][hy]++
      if (i % 6 === 0) track.push([r2(t), r2(cx), r2(cy), r2(v)])
      const sprint = v > 3.5
      if (sprint && !prevSprint) sprints++
      prevSprint = sprint
    }
    const total = speeds.length
    const moving = speeds.filter((v) => v > 0.25)
    const hsum = heat.flat().reduce((a, b) => a + b, 0) || 1
    return {
      pid,
      name: names[pid] || `P${pid + 1}`,
      team: teams[pl.side],
      side: pl.side,
      color: colors[pid],
      distance_m: r1(pl.dist[pl.dist.length - 1]),
      avg_speed_kmh: r1((moving.reduce((a, b) => a + b, 0) / Math.max(1, moving.length)) * 3.6),
      max_speed_kmh: r1(percentile(speeds, 99.5) * 3.6),
      time_moving_pct: r1((moving.length / total) * 100),
      sprints,
      energy_min: r1(Math.min(...pl.energy)),
      energy_end: r1(pl.energy[pl.energy.length - 1]),
      detection_rate_pct: r1(96 + rand() * 3.5),
      zones: {
        front: r1((zones.front / total) * 100),
        mid: r1((zones.mid / total) * 100),
        back: r1((zones.back / total) * 100),
      },
      heatmap: { ...HEAT, values: heat.map((col) => col.map((v) => Math.round((v / hsum) * 1e5) / 1e5)) },
      track,
    }
  })

  // ---------------------------------------------------------------- rallies and hits
  const per = players.map(() => ({
    shots: 0,
    by_type: {} as Partial<Record<Shot, number>>,
    smash: [] as number[],
    points_won: 0,
    errors: 0,
    net: [] as number[],
    over: [] as number[],
  }))
  const rallies: RallyInfo[] = m.rallies.map((r) => {
    const hits: HitInfo[] = r.shots.map((s) => {
      const p = per[s.hitter]
      p.shots++
      p.by_type[s.type] = (p.by_type[s.type] ?? 0) + 1
      if (s.type === 'smash') p.smash.push(s.speed)
      // apex and height over the net of the flight
      let apex = 0
      let netZ: number | null = null
      for (let k = 0; k <= 40; k++) {
        const prog = progress(k / 40, s.ease)
        const x = s.p0[0] + (s.p1[0] - s.p0[0]) * prog
        const z = s.p0[2] + (s.p1[2] - s.p0[2]) * prog + s.h * bump(prog)
        apex = Math.max(apex, z)
        if (netZ === null && (s.p0[0] - COURT.NET) * (x - COURT.NET) <= 0) netZ = z
      }
      const netClear = netZ === null ? null : r2(netZ - COURT.NET_H)
      if (netClear !== null && ['net_shot', 'drive', 'push', 'block'].includes(s.type)) p.net.push(netClear)
      if (s.p0[2] > 1.8) p.over.push(s.p0[2])
      return {
        t: r2(s.t0),
        frame: Math.round(s.t0 * FPS),
        pid: s.hitter,
        side: s.side,
        shot: s.type,
        detail: s.type,
        speed_kmh: r1(s.speed),
        contact: contactOf(s.p0[2]),
        direction: s.p1[2] < s.p0[2] - 0.5 ? 'down' : s.h > 1 ? 'up' : 'flat',
        inferred: false,
        flight_ok: true,
        contact_z: r2(s.p0[2]),
        apex_m: r2(apex),
        net_clear_m: netClear,
        elevation_deg: null,
      }
    })
    const last = r.shots[r.shots.length - 1]
    if (r.ending === 'winner') per[last.hitter].points_won++
    else per[last.hitter].errors++
    return {
      index: r.index,
      key: String(Math.round(r.serve * FPS)),
      start_t: r2(r.serve - 0.3),
      end_t: r2(r.end),
      duration_s: r2(r.end - r.serve + 0.3),
      shots: r.shots.length,
      winner_side: r.winner,
      reason: r.ending,
      confident: true,
      landing: toCourt(r.landing).map(r2) as [number, number],
      landing_in: r.ending === 'winner',
      landing_source: r.netFall ? '3d' : 'seen',
      score_after: r.scoreAfter,
      hits,
    }
  })
  const shotsTotal = rallies.reduce((a, r) => a + r.shots, 0)
  const avg = (a: number[]) => (a.length ? r2(a.reduce((x, y) => x + y, 0) / a.length) : null)
  const evPlayers = Object.fromEntries(
    per.map((p, pid) => [
      pid,
      {
        shots: p.shots,
        by_type: p.by_type,
        smash_max_kmh: r1(Math.max(0, ...p.smash)),
        smash_avg_kmh: p.smash.length ? r1(p.smash.reduce((a, b) => a + b, 0) / p.smash.length) : 0,
        points_won: p.points_won,
        errors: p.errors,
        net_clear_avg_m: avg(p.net),
        overhead_contact_avg_m: avg(p.over),
      },
    ]),
  )

  // ---------------------------------------------------------------- teams
  const teamsOut = [0, 1].map((side) => {
    const ps = players.filter((p) => p.side === side)
    let fb = 0
    let sbs = 0
    let tr = 0
    const mates = m.players.filter((p) => p.side === side)
    if (mates.length === 2) {
      for (let t = 0; t < m.duration; t += 0.2) {
        const a = playerPos(mates[0], t)
        const b = playerPos(mates[1], t)
        const dx = Math.abs(a[0] - b[0])
        const dy = Math.abs(a[1] - b[1])
        if (dx > 1.3 * dy && dx > 1) fb++
        else if (dy > 1.3 * dx && dy > 1) sbs++
        else tr++
      }
    }
    const tot = fb + sbs + tr || 1
    return {
      side,
      name: teams[side],
      players: ps.map((p) => p.pid),
      distance_m: r1(ps.reduce((a, p) => a + p.distance_m, 0)),
      ...(mates.length === 2
        ? {
            formations_pct: {
              transition: r1((tr / tot) * 100),
              front_back: r1((fb / tot) * 100),
              side_by_side: r1((sbs / tot) * 100),
            },
          }
        : {}),
    }
  })

  const lastScore = m.rallies[m.rallies.length - 1]?.scoreAfter ?? [0, 0]
  return {
    fps: FPS,
    n_frames: n,
    duration_s: r2(m.duration),
    mode: m.mode,
    players,
    teams: teamsOut,
    events: {
      camera: { f: 1120, source: 'net', corner_error: 1.1, position: [3.05, -6.4, 6.2], tape: [], posts: [] },
      flights_3d_pct: 100,
      landings_3d: rallies.filter((r) => r.landing_source === '3d').length,
      landings_seen: rallies.filter((r) => r.landing_source === 'seen').length,
      shuttle_visible_pct: 100,
      score_start: m.rallies[0]?.scoreBefore ?? [0, 0],
      score_end: lastScore,
      rallies,
      rally_count: rallies.length,
      shots_total: shotsTotal,
      avg_shots_per_rally: r1(shotsTotal / Math.max(1, rallies.length)),
      longest_rally_shots: Math.max(0, ...rallies.map((r) => r.shots)),
      points: [0, 1].map((s) => rallies.filter((r) => r.winner_side === s).length) as [number, number],
      players: evPlayers,
    },
    coach: simCoach(
      m,
      rallies,
      players.map((p) => p.name),
      teams,
    ),
  }
}

// ------------------------------------------------------------------ coaching (samples)
const tx = (fr: string, en: string): Text => ({ fr, en })

function simCoach(m: Match, rallies: RallyInfo[], names: string[], teams: [string, string]) {
  const rand = rng(1234)
  const points: CoachPoint[] = m.rallies.map((r) => {
    const last = r.shots[r.shots.length - 1]
    const winner = r.ending === 'winner'
    return {
      rally: r.index,
      key: String(Math.round(r.serve * FPS)),
      t: Math.round(last.t0 * 100) / 100,
      start_t: rallies[r.index].start_t,
      winner_side: r.winner,
      loser_side: 1 - r.winner,
      outcome: winner ? 'winner' : 'unforced_error',
      decider: last.hitter,
      confidence: winner ? 'high' : 'medium',
      headline: { fr: reasonOf(r, 'fr'), en: reasonOf(r, 'en') },
      causes:
        winner && r.shots.length > 1
          ? [
              {
                id: 'late',
                against: 1 - r.winner,
                pid: -1,
                t: last.t0,
                text: tx(
                  `Le défenseur le plus proche était à ${(1.2 + rand()).toFixed(1).replace('.', ',')} m de l’impact.`,
                  `The nearest defender was ${(1.2 + rand()).toFixed(1)} m from the landing spot.`,
                ),
              },
            ]
          : [],
    }
  })
  const tally = (side: number, won: boolean) => {
    const t = { winner: 0, forced_error: 0, unforced_error: 0, unknown: 0 }
    for (const p of points) {
      if ((p.winner_side === side) !== won) continue
      if (p.outcome === 'winner') t.winner++
      else t.unforced_error++
    }
    return t
  }
  const evidence = (side: number, types: string[]) =>
    m.rallies
      .flatMap((r) =>
        r.shots.filter((s) => s.side === side && types.includes(s.type)).map((s) => Math.round(s.t0 * 10) / 10),
      )
      .slice(0, 5)
  const item = (
    id: string,
    kind: 'tip' | 'good',
    side: number,
    pid: number,
    title: Text,
    text: Text,
    advice: Text | null,
    ev: number[],
    levels: Partial<Record<CoachLevel, Text>> | null = null,
  ): CoachItem => ({
    id,
    kind,
    side,
    pid,
    title,
    text,
    advice,
    advice_levels: levels,
    confidence: 'medium',
    score: 1,
    value: null,
    evidence: ev,
  })
  const teamsOut = [0, 1].map((side) => {
    const priorities = [
      item(
        'lift_depth',
        'tip',
        side,
        -1,
        tx('Lobs trop courts', 'Short lifts'),
        tx(
          'Les lobs retombent en moyenne à 1,3 m de la ligne de fond : l’adversaire smashe depuis le milieu du terrain.',
          'Lifts land 1.3 m short of the baseline on average: the opponents smash from mid-court.',
        ),
        tx('Lobe plus haut et vers le couloir du fond.', 'Lift higher, into the back alley.'),
        evidence(side, ['lift', 'clear']),
        {
          beginner: tx(
            'Frappe tes lobs haut et loin : mieux vaut trop long que trop court.',
            'Hit your lifts high and far: too long is better than too short.',
          ),
          intermediate: tx('Lobe plus haut et vers le couloir du fond.', 'Lift higher, into the back alley.'),
          advanced: tx(
            'Alterne lob haut pour te replacer et lob tendu dans les coins pour presser l’attaquant.',
            'Mix high lifts to recover with flatter lifts to the corners to rush the attacker.',
          ),
        },
      ),
      item(
        'formation',
        'tip',
        side,
        -1,
        tx('Côte à côte trop tard en défense', 'Late to side by side in defence'),
        tx(
          'Après vos lobs, la paire met près d’une seconde à se mettre côte à côte.',
          'After your lifts the pair takes almost a second to get side by side.',
        ),
        tx('Celui qui lobe recule en diagonale dès la frappe.', 'The lifter backs off diagonally right after hitting.'),
        evidence(side, ['lift']),
      ),
    ]
    const strengths = [
      item(
        'net',
        'good',
        side,
        -1,
        tx('Filets serrés', 'Tight net play'),
        tx(
          'Vos filets passent en moyenne à moins de 15 cm de la bande.',
          'Your net shots clear the tape by less than 15 cm on average.',
        ),
        null,
        evidence(side, ['net_shot']),
      ),
    ]
    const opp = m.players.findIndex((pl) => pl.side !== side)
    const plan: CoachPlan[] = [
      {
        id: 'lift_depth',
        kind: 'exploit',
        pid: opp,
        confidence: 'medium',
        evidence: evidence(1 - side, ['lift', 'clear']),
        text: tx(
          `Faites lever ${names[opp]} : ses lobs sont courts, prêts à smasher.`,
          `Make ${names[opp]} lift: those lifts are short, ready to be smashed.`,
        ),
      },
      {
        id: 'net',
        kind: 'use',
        pid: -1,
        confidence: 'medium',
        evidence: [],
        text: tx(
          'Amenez le jeu au filet : vous y jouez serré, l’adversaire devra lever.',
          'Bring the rally to the net: you play tight there, the opponents will have to lift.',
        ),
      },
    ]
    return {
      side,
      name: teams[side],
      metrics: { lifts_share: 0.28 + side * 0.14, first_lift_share: 0.4 + side * 0.2 },
      level: 'intermediate' as CoachLevel,
      items: [...priorities, ...strengths],
      priorities,
      strengths,
      plan,
      won: tally(side, true),
      lost: tally(side, false),
    }
  })
  const playersOut = Object.fromEntries(
    m.players.map((pl, pid) => {
      const r = () => rand()
      const items: CoachItem[] = [
        item(
          'ready',
          'tip',
          pl.side,
          pid,
          tx('Raquette basse à l’attente', 'Racket low when waiting'),
          tx(
            `${names[pid]} garde la raquette sous la taille sur ${Math.round(40 + r() * 20)} % des frappes adverses.`,
            `${names[pid]} keeps the racket below the waist on ${Math.round(40 + r() * 20)}% of the opponents’ shots.`,
          ),
          tx('Raquette devant, tête de raquette à hauteur des yeux.', 'Racket in front, head at eye level.'),
          evidence(pl.side, ['smash', 'drive']),
        ),
        item(
          'split',
          'good',
          pl.side,
          pid,
          tx('Bon split-step', 'Good split step'),
          tx(
            'Le petit saut d’appel arrive au bon moment sur la plupart des frappes adverses.',
            'The split step comes at the right time on most of the opponents’ shots.',
          ),
          null,
          [],
        ),
      ]
      return [
        pid,
        {
          metrics: {
            hip_lowering: 0.06 + r() * 0.08,
            stance_m: 0.45 + r() * 0.2,
            first_step_s: 0.22 + r() * 0.12,
            split_step_rate: 0.4 + r() * 0.4,
            racket_up_rate: 0.35 + r() * 0.4,
            base_dist_m: 0.6 + r() * 0.8,
            lift_depth_m: 1 + r() * 0.8,
            net_clear_m: 0.08 + r() * 0.15,
            overhead_contact_m: 2.3 + r() * 0.3,
            lifts_share: 0.2 + r() * 0.2,
            return_lift_share: 0.15 + r() * 0.4,
            high_attack_share: 0.5 + r() * 0.4,
          },
          level: {
            value: (pid % 2 ? 'intermediate' : 'advanced') as CoachLevel,
            estimated: true,
            score: pid % 2 ? 1.1 : 1.6,
          },
          items,
        },
      ]
    }),
  )
  return { version: 2, points, teams: teamsOut, players: playersOut }
}
