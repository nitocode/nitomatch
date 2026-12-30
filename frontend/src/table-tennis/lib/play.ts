// What the match page shows at a moment of the video, and the ball in space at any moment of a rally: read from
// match.json alone, so that the panels, the plan and the 3D replay say the same thing.
import type { Hit, Match, MatchPoint, Score, Tracks } from './api'
import { NET_Y } from './table'

/** a point stays on screen this long after its last event, and opens this long before its first */
export const AFTER_S = 2.2
export const BEFORE_S = 1.0

/** the point under way at `t` (or just over), -1 before the first */
export function pointAt(points: MatchPoint[], t: number): number {
  let at = -1
  for (let i = 0; i < points.length; i++) if (points[i].t0 - BEFORE_S <= t) at = i
  return at
}
/** how long the condensed match is: each with its moment before and after, close ones joined
 * (backend: condensed.spans) */
export function condensedSeconds(points: MatchPoint[], whole: number): number {
  let sum = 0
  let end = 0
  for (const p of points) {
    const from = Math.max(end, p.t0 - BEFORE_S)
    const to = Math.min(whole, p.t1 + AFTER_S)
    if (to > from) sum += to - from
    end = Math.max(end, to)
  }
  return sum
}
export const inPlay = (p: MatchPoint | undefined, t: number) => !!p && t >= p.t0 - BEFORE_S && t <= p.t1 + AFTER_S

export function scoreAt(match: Match, t: number): Score | null {
  const i = pointAt(match.points, t)
  if (i < 0) return match.points[0]?.score_before ?? match.score
  const p = match.points[i]
  return t >= p.t1 ? p.score_after : p.score_before
}

/** which game a score is in, from 1 */
export const gameOf = (s: Score) => s.games[0] + s.games[1] + (s.done ? 0 : 1)

export interface LiveSide {
  strokes: number
  top: number | null
}
export function liveOf(p: MatchPoint, t: number): { hits: Hit[]; last: Hit | null; sides: [LiveSide, LiveSide] } {
  const hits = p.hits.filter((h) => h.t <= t + 0.02)
  const sides: [LiveSide, LiveSide] = [
    { strokes: 0, top: null },
    { strokes: 0, top: null },
  ]
  for (const h of hits) {
    const s = sides[h.side]
    if (!s) continue
    s.strokes++
    if (h.speed_kmh != null) s.top = Math.max(s.top ?? 0, h.speed_kmh)
  }
  return { hits, last: hits.length ? hits[hits.length - 1] : null, sides }
}
/** the bounces already seen at `t`, the latest last */
export const landingsAt = (p: MatchPoint, t: number) =>
  p.hits.filter((h) => h.landing && h.landing.t <= t + 0.02).map((h) => ({ ...h.landing!, n: h.n, side: h.side }))

/** a point to look at again: decided on little, or by the score alone */
export const doubtful = (p: MatchPoint) => !p.corrected && (p.sure < 0.7 || (p.how === null && p.sure < 0.9))
export const howKey = (p: MatchPoint) => (p.corrected && !p.how ? 'corrected' : (p.how ?? 'unknown'))

/** how a point is named in the corrections: the time it starts at */
export const keyOf = (p: MatchPoint) => p.t0.toFixed(1)

export type V3 = [number, number, number]
export interface BallAt {
  p: V3
  /** the event it flies from */
  from: number
}
/** the ball `u` of the way (0 to 1) from event `i` to the next */
export function along(p: MatchPoint, i: number, u: number): V3 {
  const a = p.path[i]
  const b = p.path[i + 1]
  if (!b) return a.p
  const T = b.t - a.t
  const z = a.p[2] + (b.p[2] - a.p[2]) * u - 0.5 * (a.pull ?? -9.8) * T * T * u * (1 - u)
  return [a.p[0] + (b.p[0] - a.p[0]) * u, a.p[1] + (b.p[1] - a.p[1]) * u, z]
}
/** where the ball is at `t`, null outside the rally */
export function ballAt(p: MatchPoint, t: number): BallAt | null {
  const n = p.path.length
  if (!n || t < p.path[0].t) return null
  for (let i = 0; i + 1 < n; i++) {
    const a = p.path[i]
    const b = p.path[i + 1]
    if (t <= b.t) return { p: along(p, i, b.t > a.t ? (t - a.t) / (b.t - a.t) : 1), from: i }
  }
  return t <= p.path[n - 1].t + 0.05 ? { p: p.path[n - 1].p, from: n - 1 } : null
}
/** whose stroke the ball flies from at event `i` of the path: 0 or 1 */
export function hitterOf(p: MatchPoint, i: number): number {
  for (let k = Math.min(i, p.path.length - 1); k >= 0; k--) {
    const s = p.path[k]
    if (s.kind !== 'bounce') return s.end === p.server_end ? p.server : 1 - p.server
  }
  return p.server
}

/** where a player stands at `t`: their track, else on the way from one of their strokes to the next */
export function placeAt(p: MatchPoint, tracks: Tracks | null, side: number, t: number): [number, number] | null {
  if (tracks) {
    const row = tracks.pos[p.slots[String(side) as '0' | '1']]
    const k = Math.round((t - tracks.t0) * tracks.fps)
    for (let d = 0; row && d < 12; d++)
      for (const i of [k - d, k + d]) {
        const q = row[i]
        if (q && q[0] != null && q[1] != null) return [q[0], q[1]]
      }
  }
  const mine = p.hits.filter((h) => h.side === side && h.pos)
  if (!mine.length) return null
  const next = mine.findIndex((h) => h.t >= t)
  if (next === 0) return mine[0].pos
  if (next < 0) return mine[mine.length - 1].pos
  const [a, b] = [mine[next - 1], mine[next]]
  const u = (t - a.t) / Math.max(1e-3, b.t - a.t)
  return [a.pos![0] + (b.pos![0] - a.pos![0]) * u, a.pos![1] + (b.pos![1] - a.pos![1]) * u]
}

/** the stretch of the video a replay shows: the ball tossed before a serve that was seen, and what follows the point */
export const replaySpan = (p: MatchPoint): [number, number] => [
  Math.max(0, p.t0 - (p.path[0]?.kind === 'serve' ? 1.4 : 0.6)),
  p.t1 + 1.6,
]

/** how slowed down a replay is at `t`, 1 = not at all: each stroke is given the time to be seen */
export function slowAt(p: MatchPoint, t: number): number {
  let near = 0
  for (const h of p.hits) {
    // slowed from the end of the backswing to the follow-through
    const u = t < h.t ? (h.t - t) / 0.24 : (t - h.t) / 0.16
    if (u < 1) near = Math.max(near, (1 - u * u) ** 2)
  }
  return 1 - 0.78 * near
}

/** the plan is drawn lying down when the camera looks from the side of the table, so that it reads like the video */
export function fromTheSide(match: Match): boolean {
  const c = match.camera?.position
  return !!c && Math.abs(c[0]) > Math.abs(c[1] - NET_Y)
}
/** the camera on the other side than x = 1.525: the lying plan is turned over, end 0 staying on the left */
export const sideTurned = (match: Match) => (match.camera?.position?.[0] ?? 1) < 0

/** whether a game to `target` can end on this score: two points ahead */
export function endsAt([a, b]: [number, number], target: number): boolean {
  const high = Math.max(a, b)
  const low = Math.min(a, b)
  if (!Number.isInteger(a) || !Number.isInteger(b) || low < 0) return false
  return high === target ? high - low >= 2 : high > target && high - low === 2
}
