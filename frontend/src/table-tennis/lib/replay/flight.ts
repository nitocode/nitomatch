// The ball from before the serve to after the last event: match.json gives its flights from the first event read to the
// last one (lib/play.ts). What comes before (the ball tossed) and after (it goes on, falls, rolls) was not measured: it
// is played out so that the rally does not start and stop in mid-air, and marked as such (`told: false`).
import type { MatchPoint } from '../api'
import { ballAt, type V3 } from '../play'
import { HEIGHT, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH } from '../table'

export const RADIUS = 0.02
/** how long the ball is in the air before a serve: thrown some 45 cm up, more than the 16 cm of the rules */
export const TOSS_S = 0.6
const G = 9.81
/** drag of a ball of 2.7 g and 40 mm, per metre flown */
const DRAG = 0.126
const STEP_S = 1 / 240
const AFTER_S = 2

export interface Shown {
  p: V3
  /** the event of the path it flies from, -1 before the first one */
  from: number
  /** on its measured path */
  told: boolean
}

/** the speed of the ball (m/s) just after event `i`, or just before event `i + 1` */
export function speedAlong(p: MatchPoint, i: number, end: 0 | 1): V3 | null {
  const a = p.path[i]
  const b = p.path[i + 1]
  if (!a || !b) return null
  const T = Math.max(1e-3, b.t - a.t)
  const pull = a.pull ?? -9.8
  const vz = (b.p[2] - a.p[2]) / T + (end ? 0.5 : -0.5) * pull * T
  return [(b.p[0] - a.p[0]) / T, (b.p[1] - a.p[1]) / T, vz]
}

/** how the ball leaves the last event, by how the point ended; null when nothing says it */
function leaves(p: MatchPoint): V3 | null {
  const n = p.path.length
  const last = p.path[n - 1]
  if (last.kind === 'bounce') {
    const v = speedAlong(p, n - 2, 1)
    return v && [v[0] * 0.85, v[1] * 0.85, Math.max(1.2, Math.abs(v[2]) * 0.86)]
  }
  if (p.how !== 'net' && p.how !== 'out') return null
  const way = last.end === 0 ? 1 : -1
  const hit = p.hits.find((h) => Math.abs(h.t - last.t) < 0.06)
  const pace = Math.min(16, Math.max(5, (hit?.speed_kmh ?? 28) / 3.6))
  // into the net half way up, or over the far end line
  const y = p.how === 'net' ? NET_Y : way > 0 ? LENGTH + 0.35 : -0.35
  const z = p.how === 'net' ? NET_H * 0.55 : 0.12
  const x = p.how === 'net' ? last.p[0] * 0.6 + (WIDTH / 2) * 0.4 : WIDTH - last.p[0]
  const T = Math.max(0.08, Math.abs(y - last.p[1]) / pace)
  return [(x - last.p[0]) / T, (y - last.p[1]) / T, (z - last.p[2]) / T + 0.5 * G * T]
}

/** the ball left to itself after the last event: gravity, the air, the table, the net and the floor */
export function goesOn(p: MatchPoint): V3[] {
  const v = p.path.length ? leaves(p) : null
  if (!v) return []
  const at: V3 = [...p.path[p.path.length - 1].p]
  const out: V3[] = [[...at]]
  for (let k = 1; k * STEP_S <= AFTER_S; k++) {
    const was: V3 = [...at]
    const s = Math.hypot(...v)
    for (const c of [0, 1, 2]) v[c] -= DRAG * s * v[c] * STEP_S
    v[2] -= G * STEP_S
    for (const c of [0, 1, 2]) at[c] += v[c] * STEP_S
    const across = at[0] > -POST_OUT && at[0] < WIDTH + POST_OUT
    if ((was[1] - NET_Y) * (at[1] - NET_Y) <= 0 && was[1] !== at[1] && at[2] > 0 && at[2] < NET_H && across) {
      at[1] = was[1]
      v[1] *= -0.08
      v[0] *= 0.3
      v[2] *= 0.3
    }
    const over = at[0] > 0 && at[0] < WIDTH && at[1] > 0 && at[1] < LENGTH
    const ground = over && was[2] >= RADIUS ? RADIUS : RADIUS - HEIGHT
    if (at[2] < ground && v[2] < 0) {
      at[2] = ground
      v[2] *= ground > 0 ? -0.86 : -0.72
      v[0] *= 0.9
      v[1] *= 0.9
    }
    out.push([...at])
  }
  return out
}

export class Flight {
  private after: V3[]
  /** the hand the ball is tossed from, once the server is known (motion.ts): under the contact until then */
  hand: V3 | null = null
  constructor(readonly point: MatchPoint) {
    this.after = goesOn(point)
  }
  /** the ball tossed for a serve that was seen: up from the hand, met as it comes down; it lies on
   * the hand until then */
  tossAt(t: number): V3 | null {
    const s = this.point.path[0]
    if (s?.kind !== 'serve' || t >= s.t) return null
    const left = Math.min(TOSS_S, s.t - t)
    const [x, y, z] = this.hand ?? s.p
    const u = 1 - left / TOSS_S
    const high = 0.5 * G * left * (TOSS_S - left)
    return [x + (s.p[0] - x) * u, y + (s.p[1] - y) * u, z + (s.p[2] - z) * u + high]
  }
  /** how the ball leaves event `i` */
  leaving(i: number): V3 | null {
    if (i + 1 < this.point.path.length) return speedAlong(this.point, i, 0)
    const [a, b] = this.after
    return b ? [(b[0] - a[0]) / STEP_S, (b[1] - a[1]) / STEP_S, (b[2] - a[2]) / STEP_S] : null
  }
  /** where the ball is shown at `t`, null when it is nowhere to be seen */
  at(t: number): Shown | null {
    const path = this.point.path
    if (!path.length) return null
    const toss = this.tossAt(t)
    if (toss) return { p: toss, from: -1, told: false }
    const end = path[path.length - 1].t
    if (t <= end) {
      const b = ballAt(this.point, t)
      return b && { ...b, told: true }
    }
    const k = (t - end) / STEP_S
    const i = Math.floor(k)
    if (i + 1 >= this.after.length) return null
    const [a, b] = [this.after[i], this.after[i + 1]]
    const u = k - i
    return { p: [0, 1, 2].map((c) => a[c] + (b[c] - a[c]) * u) as V3, from: path.length - 1, told: false }
  }
}
