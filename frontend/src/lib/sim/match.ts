/**
 * A synthetic badminton match, used by the landing page and the demo.
 *
 * Nothing here is measured: it is a deterministic stream of rallies (players, shuttle,
 * shots, score) shaped like what the real pipeline extracts from a video, so the fake
 * video and its HUD behave like the real thing. It follows the rules the score decoder
 * relies on: the winner serves next, the service court follows the server's score parity
 * and, in doubles, the serving pair swaps courts only when it wins on its own serve.
 */
import type { Mode } from '../api'

export type V2 = [number, number]
export type V3 = [number, number, number]

export type ShotType =
  | 'serve_short'
  | 'serve_long'
  | 'clear'
  | 'drop'
  | 'smash'
  | 'drive'
  | 'push'
  | 'lift'
  | 'net_shot'
  | 'net_kill'
  | 'block'
export type Ending = 'winner' | 'out' | 'net'

/** BWF court, metres. x along the court (net at 6.7), y across, z up. Side 0 is x < 6.7. */
export const COURT = { L: 13.4, W: 6.1, NET: 6.7, SHORT: 1.98, LONG_D: 0.76, SINGLES: 0.46, NET_H: 1.55 }

export interface Shot {
  t0: number
  t1: number
  hitter: number
  side: 0 | 1
  type: ShotType
  p0: V3
  p1: V3
  /** height of the bump above the straight line, metres */
  h: number
  /** horizontal deceleration of the shuttle (drag), 0 = none */
  ease: number
  /** speed off the racket, km/h */
  speed: number
}

export interface Rally {
  index: number
  /** players walk to their serve positions from here */
  setup: number
  serve: number
  /** shuttle on the floor */
  end: number
  shots: Shot[]
  winner: 0 | 1
  ending: Ending
  landing: V3
  /** the shuttle that hit the net falls from here */
  netFall: { t0: number; p0: V3 } | null
  server: number
  scoreBefore: [number, number]
  scoreAfter: [number, number]
}

export interface Key {
  t: number
  x: number
  y: number
}

export interface SimPlayer {
  side: 0 | 1
  height: number
  keys: Key[]
  /** sampled every SAMPLE s: cumulative distance (m), speed (m/s), energy (0-100) */
  dist: Float32Array
  speed: Float32Array
  energy: Float32Array
}

export interface Match {
  mode: Mode
  duration: number
  rallies: Rally[]
  players: SimPlayer[]
}

export interface MatchOptions {
  mode: Mode
  seed?: number
  level?: 'club' | 'pro'
  rallies?: number
  startScore?: [number, number]
}

export const SAMPLE = 1 / 30

// ------------------------------------------------------------------ helpers
export function rng(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const smooth = (u: number) => u * u * (3 - 2 * u)

/** x of a point `d` metres from the net on `side` */
const xAt = (side: number, d: number) => (side === 0 ? COURT.NET - d : COURT.NET + d)
/** y of the middle of a service court: a player facing the net has his right court at y < 3.05 on side 0 */
const courtY = (side: number, right: boolean, off = 1.4) =>
  (side === 0) === right ? COURT.W / 2 - off : COURT.W / 2 + off

function pick<T extends string>(r: () => number, table: [T, number][]): T {
  const tot = table.reduce((s, [, w]) => s + w, 0)
  let v = r() * tot
  for (const [k, w] of table) {
    v -= w
    if (v <= 0) return k
  }
  return table[table.length - 1][0]
}

const NEXT: Record<ShotType, [ShotType, number][]> = {
  serve_short: [
    ['net_shot', 0.35],
    ['push', 0.3],
    ['lift', 0.35],
  ],
  serve_long: [
    ['clear', 0.3],
    ['smash', 0.35],
    ['drop', 0.35],
  ],
  clear: [
    ['smash', 0.45],
    ['clear', 0.2],
    ['drop', 0.35],
  ],
  lift: [
    ['smash', 0.5],
    ['clear', 0.15],
    ['drop', 0.35],
  ],
  smash: [
    ['block', 0.45],
    ['lift', 0.35],
    ['drive', 0.2],
  ],
  drop: [
    ['net_shot', 0.4],
    ['lift', 0.45],
    ['push', 0.15],
  ],
  net_shot: [
    ['net_shot', 0.3],
    ['lift', 0.5],
    ['net_kill', 0.2],
  ],
  push: [
    ['drive', 0.4],
    ['lift', 0.3],
    ['drop', 0.3],
  ],
  drive: [
    ['drive', 0.45],
    ['push', 0.3],
    ['drop', 0.25],
  ],
  block: [
    ['net_shot', 0.35],
    ['lift', 0.4],
    ['push', 0.25],
  ],
  net_kill: [
    ['block', 0.5],
    ['lift', 0.5],
  ],
}

/** racket height at contact */
const CONTACT_Z: Record<ShotType, [number, number]> = {
  serve_short: [0.95, 1.05],
  serve_long: [0.9, 1.05],
  clear: [2.3, 2.6],
  drop: [2.3, 2.6],
  smash: [2.5, 2.8],
  drive: [1.2, 1.5],
  push: [0.85, 1.1],
  lift: [0.3, 0.6],
  net_shot: [0.8, 1.2],
  net_kill: [1.4, 1.7],
  block: [0.6, 0.9],
}
/** where the shot goes: distance from the net on the other side */
const DEPTH: Record<ShotType, [number, number]> = {
  serve_short: [COURT.SHORT + 0.15, COURT.SHORT + 0.5],
  serve_long: [5.4, 6.1],
  clear: [5.2, 6.2],
  lift: [5.0, 6.1],
  smash: [2.5, 4.8],
  drop: [1.0, 2.3],
  drive: [2.8, 4.5],
  push: [2.2, 3.6],
  net_shot: [0.4, 1.3],
  net_kill: [1.2, 3.0],
  block: [0.6, 1.7],
}
/** flight time, s */
const DURATION: Record<ShotType, [number, number]> = {
  serve_short: [0.75, 0.9],
  serve_long: [1.35, 1.6],
  clear: [1.45, 1.8],
  lift: [1.3, 1.6],
  smash: [0.42, 0.58],
  drop: [0.95, 1.2],
  drive: [0.5, 0.68],
  push: [0.6, 0.8],
  net_shot: [0.8, 1.0],
  net_kill: [0.32, 0.42],
  block: [0.7, 0.9],
}
/** bump of the flight above the straight line, m */
const APEX: Record<ShotType, [number, number]> = {
  serve_short: [0.3, 0.45],
  serve_long: [3.2, 4.2],
  clear: [3.0, 4.4],
  lift: [3.2, 4.4],
  smash: [0, 0.15],
  drop: [0.5, 0.9],
  drive: [0.1, 0.25],
  push: [0.25, 0.45],
  net_shot: [0.3, 0.5],
  net_kill: [0, 0.1],
  block: [0.35, 0.6],
}
const EASE: Record<ShotType, number> = {
  serve_short: 1.2,
  serve_long: 3.5,
  clear: 5,
  lift: 4.5,
  smash: 5,
  drop: 3,
  drive: 2.5,
  push: 2,
  net_shot: 1.2,
  net_kill: 3,
  block: 1.5,
}
/** speed off the racket, km/h, for a club player (pro: x1.3) */
const SPEED: Record<ShotType, [number, number]> = {
  serve_short: [30, 45],
  serve_long: [90, 120],
  clear: [140, 190],
  lift: [90, 130],
  smash: [170, 250],
  drop: [60, 90],
  drive: [110, 160],
  push: [50, 80],
  net_shot: [15, 30],
  net_kill: [150, 210],
  block: [40, 60],
}
const WIN_P: Record<ShotType, number> = {
  smash: 0.75,
  net_kill: 0.85,
  drop: 0.6,
  drive: 0.55,
  push: 0.5,
  clear: 0.35,
  lift: 0.3,
  net_shot: 0.5,
  block: 0.4,
  serve_short: 0.3,
  serve_long: 0.35,
}
const ATTACK = new Set<ShotType>(['smash', 'drop', 'net_kill', 'push', 'drive', 'net_shot', 'serve_short'])

/** horizontal progress of a flight at time fraction u (drag: fast start, slow end) */
export function progress(u: number, a: number): number {
  return a <= 0 ? u : Math.log(1 + a * u) / Math.log(1 + a)
}
/** bump shape along the flight, apex late (p > 1) and steep descent, max 1 */
const P_BUMP = 1.6
const BUMP_MAX = Math.pow(P_BUMP / (P_BUMP + 1), P_BUMP) / (P_BUMP + 1)
export const bump = (s: number) => (Math.pow(clamp(s, 0, 1), P_BUMP) * (1 - s)) / BUMP_MAX

export function flightPos(sh: Shot, t: number): V3 {
  const u = clamp((t - sh.t0) / (sh.t1 - sh.t0), 0, 1)
  const s = progress(u, sh.ease)
  return [lerp(sh.p0[0], sh.p1[0], s), lerp(sh.p0[1], sh.p1[1], s), lerp(sh.p0[2], sh.p1[2], s) + sh.h * bump(s)]
}

/** speed of the shuttle now, km/h (quadratic drag, terminal speed ~6.7 m/s: L = v²/g = 4.6 m) */
export function liveSpeed(sh: Shot, t: number): number {
  const v0 = sh.speed / 3.6
  return (v0 / (1 + (v0 * Math.max(0, t - sh.t0)) / 4.6)) * 3.6
}

// ------------------------------------------------------------------ build
export function buildMatch(o: MatchOptions): Match {
  const r = rng(o.seed ?? 7)
  const range = ([a, b]: [number, number]) => lerp(a, b, r())
  const pro = o.level === 'pro'
  const doubles = o.mode === 'doubles'
  const n = doubles ? 4 : 2
  const sideOf = (p: number) => (doubles ? (p < 2 ? 0 : 1) : p) as 0 | 1
  const members = (side: number) => (doubles ? [side * 2, side * 2 + 1] : [side])
  const partner = (p: number) => (doubles ? p ^ 1 : p)

  const players: SimPlayer[] = Array.from({ length: n }, (_, p) => ({
    side: sideOf(p),
    height: 1.7 + r() * 0.16,
    keys: [],
    dist: new Float32Array(0),
    speed: new Float32Array(0),
    energy: new Float32Array(0),
  }))
  const last = (p: number): Key => players[p].keys[players[p].keys.length - 1]
  const key = (p: number, t: number, x: number, y: number) => {
    const ks = players[p].keys
    while (ks.length && ks[ks.length - 1].t >= t - 1e-3) ks.pop()
    ks.push({ t, x: clamp(x, -1.2, COURT.L + 1.2), y: clamp(y, -0.8, COURT.W + 0.8) })
  }
  const hold = (p: number, t: number) => {
    const k = last(p)
    if (k && t > k.t) players[p].keys.push({ t, x: k.x, y: k.y })
  }

  const score: [number, number] = [...(o.startScore ?? [0, 0])] as [number, number]
  let serving: 0 | 1 = score[0] >= score[1] ? 0 : 1
  // player of each side standing in its right service court
  const right = [members(0)[0], members(1)[0]]
  if (doubles && score[serving] % 2 === 1) right[serving] = partner(right[serving])

  const rallies: Rally[] = []
  let t = 0
  const count = o.rallies ?? 8
  for (let ri = 0; ri < count; ri++) {
    const s = serving
    const other = (1 - s) as 0 | 1
    const even = score[s] % 2 === 0
    const server = doubles ? (even ? right[s] : partner(right[s])) : s
    const receiver = doubles ? (even ? right[other] : partner(right[other])) : other

    // ---- serve setup
    const setup = t
    const serveT = t + 1.9
    const setupPos = (p: number): V2 => {
      const side = sideOf(p)
      const inRight = doubles ? right[side] === p : even
      if (!doubles) {
        return side === s ? [xAt(side, 3.1), courtY(side, even, 0.6)] : [xAt(side, 3.4), courtY(side, even, 0.7)]
      }
      if (p === server) return [xAt(side, COURT.SHORT + 0.35), courtY(side, inRight, 0.45)]
      if (p === receiver) return [xAt(side, COURT.SHORT + 0.6), courtY(side, inRight, 0.7)]
      if (side === s) return [xAt(side, 4.4), courtY(side, inRight, 0.35)]
      return [xAt(side, 4.6), courtY(side, inRight, 1.4)]
    }
    for (let p = 0; p < n; p++) {
      const [x, y] = setupPos(p)
      if (!players[p].keys.length) key(p, 0, x, y)
      hold(p, setup + 0.4)
      key(p, setup + 1.4, x, y)
      key(p, serveT, x, y)
    }

    // ---- shot types
    const len = 1 + Math.floor(Math.pow(r(), 1.15) * 11) + (r() < 0.25 ? 0 : 2)
    const types: ShotType[] = [
      doubles ? (r() < 0.8 ? 'serve_short' : 'serve_long') : r() < 0.7 ? 'serve_long' : 'serve_short',
    ]
    for (let k = 1; k < len; k++) types.push(pick(r, NEXT[types[k - 1]]))
    const lastType = types[types.length - 1]
    const ending: Ending =
      r() < WIN_P[lastType]
        ? 'winner'
        : ['net_shot', 'drop', 'block', 'serve_short', 'smash', 'drive'].includes(lastType) && r() < 0.6
          ? 'net'
          : 'out'

    // ---- geometry
    const shots: Shot[] = []
    let hitter = server
    let [sx, sy] = setupPos(server)
    const sdir = s === 0 ? 1 : -1
    let p0: V3 = [sx + 0.3 * sdir, sy + (s === 0 ? -0.25 : 0.25), range(CONTACT_Z[types[0]])]
    let t0 = serveT
    let landing: V3 = [0, 0, 0]
    let netFall: Rally['netFall'] = null
    for (let k = 0; k < types.length; k++) {
      const type = types[k]
      const side = sideOf(hitter)
      const to = (1 - side) as 0 | 1
      const dir = side === 0 ? 1 : -1
      const isLast = k === types.length - 1
      const T = range(DURATION[type]) * (pro ? 0.88 : 1)
      let p1: V3
      if (k === 0) {
        // serve: into the receiver's service court, diagonal
        const ry = courtY(to, doubles ? right[to] === receiver : even, 0.9 + r() * 0.5)
        p1 = [xAt(to, range(DEPTH[type])), ry, 0]
      } else {
        p1 = [xAt(to, range(DEPTH[type])), lerp(0.7, COURT.W - 0.7, r()), 0]
      }
      if (isLast && ending === 'out') {
        if (r() < 0.55 || type === 'clear' || type === 'lift') p1[0] = xAt(to, COURT.NET + 0.15 + r() * 0.5)
        else p1[1] = r() < 0.5 ? -0.2 - r() * 0.3 : COURT.W + 0.2 + r() * 0.3
      }
      if (isLast && ending === 'net') p1 = [COURT.NET - dir * 0.04, p1[1], range([0.95, 1.4])]
      const nextType = types[k + 1]
      if (!isLast) p1[2] = range(CONTACT_Z[nextType])
      // bump, then make sure the shuttle clears the net (unless it goes into it)
      let h = range(APEX[type])
      const ease = EASE[type]
      if (!(isLast && ending === 'net')) {
        const sNet = (COURT.NET - p0[0]) / (p1[0] - p0[0])
        if (sNet > 0 && sNet < 1) {
          const zLine = lerp(p0[2], p1[2], sNet)
          const need = COURT.NET_H + 0.08 + r() * (type === 'net_shot' || type === 'serve_short' ? 0.08 : 0.4)
          const b = bump(sNet)
          if (zLine + h * b < need && b > 0.05) h = (need - zLine) / b
        }
      }
      let speed = range(SPEED[type]) * (pro ? 1.3 : 1)
      if (type === 'smash' && pro) speed = Math.min(speed, 340)
      shots.push({ t0, t1: t0 + T, hitter, side, type, p0, p1, h, ease, speed })

      // ---- players: the receiver runs to the shuttle, the others to their formation
      const t1 = t0 + T
      const mid = t0 + Math.min(0.55, T * 0.55)
      let next = -1
      if (!isLast) {
        const cand = members(to)
        next = k === 0 ? receiver : cand.reduce((b, p) => (dist2(last(p), p1) < dist2(last(b), p1) ? p : b), cand[0])
        const ndir = to === 0 ? 1 : -1
        // stand behind and beside the contact point (racket on the right)
        const reach = p1[2] > 1.8 ? 0.35 : 0.55
        key(next, t1, p1[0] - ndir * reach, p1[1] + ndir * 0.35)
      }
      const attackSide = ATTACK.has(type) ? side : to
      for (const sd of [0, 1] as const) {
        const ms = members(sd).filter((p) => p !== next)
        const atk = sd === attackSide
        for (const p of ms) {
          let target: V2
          if (!doubles) target = [xAt(sd, 3.4), COURT.W / 2]
          else {
            const mate = partner(p)
            const mateFront = Math.abs(last(mate).x - COURT.NET) < Math.abs(last(p).x - COURT.NET)
            if (atk) {
              const front = p === next ? true : mate === next ? !(Math.abs(p1[0] - COURT.NET) < 3) : !mateFront
              target = front ? [xAt(sd, 1.9), COURT.W / 2 + (p1[1] - COURT.W / 2) * 0.3] : [xAt(sd, 4.4), COURT.W / 2]
            } else {
              const lane = mate === next ? (p1[1] < COURT.W / 2 ? 1 : 0) : last(p).y < last(mate).y ? 0 : 1
              target = [xAt(sd, 3.4), lane === 0 ? 1.55 : COURT.W - 1.55]
            }
          }
          if (p === hitter)
            key(p, Math.max(t0 + 0.15, mid), lerp(last(p).x, target[0], 0.4), lerp(last(p).y, target[1], 0.4))
          key(p, isLast ? t1 : Math.min(t1 - 0.05, mid + 0.35), target[0], target[1])
        }
      }

      if (isLast) {
        if (ending === 'net') {
          const fallT = 0.45
          netFall = { t0: t1, p0: p1 }
          landing = [COURT.NET - dir * 0.25, p1[1], 0]
          t0 = t1 + fallT
        } else {
          landing = p1
          t0 = t1
        }
      } else {
        hitter = next
        p0 = p1
        t0 = t1
      }
    }
    const end = t0
    const lastShot = shots[shots.length - 1]
    const winner = (ending === 'winner' ? lastShot.side : 1 - lastShot.side) as 0 | 1
    for (let p = 0; p < n; p++) {
      hold(p, end + 0.5)
    }
    const before: [number, number] = [score[0], score[1]]
    if (winner === s) {
      if (doubles) right[s] = partner(right[s])
    } else serving = winner
    score[winner]++
    rallies.push({
      index: ri,
      setup,
      serve: serveT,
      end,
      shots,
      winner,
      ending,
      landing,
      netFall,
      server,
      scoreBefore: before,
      scoreAfter: [score[0], score[1]],
    })
    t = end + 2.6
    // the game is over: the "video" ends here
    const hi = Math.max(score[0], score[1])
    if (hi >= 30 || (hi >= 21 && Math.abs(score[0] - score[1]) >= 2)) break
  }
  const duration = t
  for (let p = 0; p < n; p++) hold(p, duration)
  for (const pl of players) sampleStats(pl, duration)
  return { mode: o.mode, duration, rallies, players }
}

function dist2(k: Key, p: V3) {
  return (k.x - p[0]) ** 2 + (k.y - p[1]) ** 2
}

// ------------------------------------------------------------------ queries
export function playerPos(pl: SimPlayer, t: number): V2 {
  const ks = pl.keys
  if (t <= ks[0].t) return [ks[0].x, ks[0].y]
  let lo = 0
  let hi = ks.length - 1
  if (t >= ks[hi].t) return [ks[hi].x, ks[hi].y]
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1
    if (ks[m].t <= t) lo = m
    else hi = m
  }
  const a = ks[lo]
  const b = ks[hi]
  const u = smooth((t - a.t) / Math.max(1e-6, b.t - a.t))
  return [lerp(a.x, b.x, u), lerp(a.y, b.y, u)]
}

function sampleStats(pl: SimPlayer, duration: number) {
  const n = Math.ceil(duration / SAMPLE) + 2
  pl.dist = new Float32Array(n)
  pl.speed = new Float32Array(n)
  pl.energy = new Float32Array(n)
  let prev = playerPos(pl, 0)
  let d = 0
  let e = 100
  for (let i = 0; i < n; i++) {
    const p = playerPos(pl, i * SAMPLE)
    const step = Math.hypot(p[0] - prev[0], p[1] - prev[1])
    d += step
    const v = step / SAMPLE
    // video-game gauge: running costs, standing still gives it back
    e = clamp(e - SAMPLE * (v * 1.1) + SAMPLE * (v < 0.6 ? 2.2 : 0), 30, 100)
    pl.dist[i] = d
    pl.speed[i] = i ? pl.speed[i - 1] * 0.8 + v * 0.2 : 0
    pl.energy[i] = e
    prev = p
  }
}

export function sampleAt(arr: Float32Array, t: number): number {
  const i = clamp(Math.floor(t / SAMPLE), 0, arr.length - 1)
  return arr[i]
}

export interface ShuttleState {
  pos: V3
  /** in play (flying): the HUD locks on it */
  flying: boolean
  shot: Shot | null
  rally: Rally | null
}

/** rally being played (from its setup to 2.6 s after the landing) */
export function rallyAt(m: Match, t: number): Rally | null {
  for (const r of m.rallies) if (t >= r.setup && t < r.end + 2.6) return r
  return null
}

export function shuttleAt(m: Match, t: number): ShuttleState | null {
  const r = rallyAt(m, t)
  if (!r) return null
  if (t < r.serve) {
    // in the server's left hand, in front of the body
    const pl = m.players[r.server]
    const [x, y] = playerPos(pl, t)
    const d = pl.side === 0 ? 1 : -1
    return { pos: [x + 0.36 * d, y + 0.12 * d, 0.97], flying: false, shot: null, rally: r }
  }
  for (const sh of r.shots) {
    if (t >= sh.t0 && t < sh.t1) return { pos: flightPos(sh, t), flying: true, shot: sh, rally: r }
  }
  const lastShot = r.shots[r.shots.length - 1]
  if (r.netFall && t < r.end) {
    const u = (t - r.netFall.t0) / (r.end - r.netFall.t0)
    const p = r.netFall.p0
    return { pos: [lerp(p[0], r.landing[0], u), p[1], lerp(p[2], 0.02, u * u)], flying: true, shot: lastShot, rally: r }
  }
  if (t >= r.end) return { pos: [r.landing[0], r.landing[1], 0.02], flying: false, shot: lastShot, rally: r }
  return null
}

/** last shot hit before t in the current rally */
export function lastShotAt(m: Match, t: number): Shot | null {
  const r = rallyAt(m, t)
  if (!r) return null
  let out: Shot | null = null
  for (const sh of r.shots) if (sh.t0 <= t) out = sh
  return out
}

export function scoreAt(m: Match, t: number): [number, number] {
  let s: [number, number] = m.rallies[0]?.scoreBefore ?? [0, 0]
  for (const r of m.rallies) {
    if (t >= r.end) s = r.scoreAfter
    else break
  }
  return s
}

/** formation of a doubles pair: front/back or side by side */
export function formation(m: Match, side: 0 | 1, t: number): 'front_back' | 'side_by_side' {
  const ps = m.players.filter((p) => p.side === side)
  if (ps.length < 2) return 'side_by_side'
  const a = playerPos(ps[0], t)
  const b = playerPos(ps[1], t)
  return Math.abs(a[0] - b[0]) > Math.abs(a[1] - b[1]) ? 'front_back' : 'side_by_side'
}
