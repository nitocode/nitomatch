/** 3D replay of the demo: the synthetic match turned into the backend's replay format. */
import type { ReplayScene, V3 } from '../replay'
import { COURT, playerPos, shuttleAt, type Match } from './match'
import { CAMERAS, poseOf, type CameraKey } from './render'
import { reasonOf } from './hud'
import { toCourt } from './stats'

const FPS = 30
const c3 = (p: V3 | [number, number, number]): V3 => {
  const [x, y] = toCourt(p)
  return [x, y, p[2]]
}

export function simReplay(
  m: Match,
  t0: number,
  t1: number,
  names: string[],
  teams: [string, string],
  colors: string[],
  camera: CameraKey,
): ReplayScene {
  const start = Math.max(0, t0)
  const end = Math.min(m.duration - 0.05, t1)
  const n = Math.max(2, Math.round((end - start) * FPS) + 1)
  const players = m.players.map((pl, pid) => ({
    pid,
    name: names[pid] || `P${pid + 1}`,
    side: pl.side,
    color: colors[pid],
    pos: [] as ([number, number] | null)[],
    joints: [] as (number[] | null)[],
  }))
  const shuttle: (V3 | null)[] = []
  const src: number[] = []
  for (let i = 0; i < n; i++) {
    const t = start + i / FPS
    const sh = shuttleAt(m, t)
    m.players.forEach((pl, pid) => {
      players[pid].pos.push(toCourt(playerPos(pl, t)).map((v) => Math.round(v * 100) / 100) as [number, number])
      const pose = poseOf(m, pid, t, sh)
      players[pid].joints.push(pose.joints.flatMap((j) => c3(j).map((v) => Math.round(v * 1000) / 1000)))
    })
    // the shuttle in play only (not in a hand or lying on the floor long after)
    const shown = sh && (sh.flying || (sh.rally && t <= sh.rally.end + 1.5) || t < (sh.rally?.serve ?? 0))
    shuttle.push(shown && sh ? c3(sh.pos) : null)
    // only flights draw the shuttle path (not the shuttle in a hand or on the floor)
    src.push(shown && sh?.flying ? 1 : 0)
  }
  const rallies = m.rallies
    .filter((r) => r.end >= start - 3 && r.serve <= end + 3)
    .map((r) => ({
      index: r.index,
      key: String(Math.round(r.serve * FPS)),
      start_t: r.serve - 0.3,
      end_t: r.end,
      winner_side: r.winner,
      reason: r.ending,
      landing: toCourt(r.landing),
      landing_in: r.ending === 'winner',
      landing_t: r.end,
      score_before: r.scoreBefore,
      score_after: r.scoreAfter,
      headline: { fr: reasonOf(r, 'fr'), en: reasonOf(r, 'en') },
    }))
  const hits = m.rallies.flatMap((r) =>
    r.shots
      .filter((s) => s.t0 >= start - 1 && s.t0 <= end + 1)
      .map((s) => ({
        t: s.t0,
        pid: s.hitter,
        side: s.side,
        shot: s.type,
        speed_kmh: Math.round(s.speed),
        inferred: false,
      })),
  )
  const cam = CAMERAS[camera]
  return {
    version: 1,
    sport: 'badminton',
    fps: FPS,
    t0: start,
    n,
    mode: m.mode,
    teams,
    court: { width: COURT.W, length: COURT.L, net_y: COURT.NET, net_post_h: 1.55, net_center_h: 1.524 },
    camera: { position: c3(cam.pos), target: c3(cam.target), up: [0, 0, 1], fov: cam.fov, aspect: 16 / 9 },
    players,
    shuttle,
    shuttle_src: src,
    hits,
    rallies,
    quality: { joints_pct: 100, shuttle_fit_pct: 100, shuttle_est_pct: 0 },
    simulated: true,
  }
}
