// The body as its joints allow it: a posture is a row of joint angles, each within what a player's joint can do, and
// the places of the bones follow from the angles. The racket is held in the hand (rig.ts) and goes where the arm takes
// it, never the other way round: a wrist cannot be bent further than a wrist bends.
//
// To put the blade on a ball, the angles are searched (`settle`): the ones nearest to the gesture's own that do it.
import { Quaternion, Vector3 } from 'three'
import { clamp } from './keys'
import {
  capOf,
  FOREARM,
  frame,
  type Frames,
  HOLD,
  JOINTS,
  mirrored,
  REST,
  SOLE,
  THUMB_UP,
  TWIST,
  UPPER_ARM,
} from '../../../lib/figure/rig'
import { BLADE } from './racket'

/** The numbers of a posture. Angles in radians, lengths in metres.
 *  - hips, chest: turned to the left above 0; lean: forward; roll: to the right;
 *  - sink: how much lower than standing; side: the hips' place across, from the middle of the feet;
 *  - of each arm: the shoulder's turn from an arm that hangs (forward `fwd`, away from the body `out`, forearm brought
 *    across the body `spin`), the elbow's bend, the forearm's pronation (palm down), the wrist's extension (to the back
 *    of the hand) and tilt to the thumb's side;
 *  - width, stagger: the feet apart, and how far the right one is behind; alert: on their toes, from 0 to 1;
 *  - x, y: the feet's place, only while a stroke is looked for. */
const NAMES = [
  ...(['hips', 'chest', 'lean', 'roll', 'sink', 'side'] as const),
  ...(['fwd', 'out', 'spin', 'elbow', 'pron', 'ext', 'thumb'] as const),
  ...(['fwdL', 'outL', 'spinL', 'elbowL', 'pronL', 'extL', 'thumbL'] as const),
  ...(['width', 'stagger', 'alert', 'x', 'y'] as const),
]
export type Joint = (typeof NAMES)[number]
export type Posture = number[]
export const AT = Object.fromEntries(NAMES.map((n, i) => [n, i])) as Record<Joint, number>
export const JOINT_COUNT = NAMES.length

const RAD = Math.PI / 180
const ARM_LIMITS: [number, number][] = [
  [-50, 125],
  [-20, 100],
  [-75, 80],
  [12, 138],
  [-75, 75],
  [-40, 38],
  [-24, 16],
]
/** the least and the most of every number: for the joints, well within what is measured on healthy adults (wrist 70
 * degrees each way, 20 to the thumb's side and 30 to the other, forearm 80 each way), as a player hits far from them */
export const LIMITS: [number, number][] = [
  [-75, 50],
  [-95, 60],
  [0, 62],
  [-22, 22],
]
  .map(([a, b]): [number, number] => [a * RAD, b * RAD])
  .concat(
    [
      [-0.03, 0.34],
      [-0.22, 0.22],
    ],
    [...ARM_LIMITS, ...ARM_LIMITS].map(([a, b]) => [a * RAD, b * RAD]),
    [
      [0.2, 0.95],
      [-0.4, 0.5],
      [0, 1],
      [-9, 9],
      [-9, 9],
    ],
  )
export const within = (q: Posture): Posture => q.map((x, i) => clamp(x, ...LIMITS[i]))

/** a posture told in degrees (lengths in metres), from another one */
export function posture(from: Posture, told: Partial<Record<Joint, number>>): Posture {
  const q = [...from]
  for (const [k, x] of Object.entries(told)) {
    const i = AT[k as Joint]
    q[i] = i < AT.sink || (i >= AT.fwd && i <= AT.thumbL) ? x * RAD : x
  }
  return q
}

const v = (x: number, y: number, z: number) => new Vector3(x, y, z)
const [X, Y, Z] = [v(1, 0, 0), v(0, 1, 0), v(0, 0, 1)]
const about = (axis: Vector3, angle: number) => new Quaternion().setFromAxisAngle(axis, angle)
/** turned by `yaw`, then leaning forward, then to the right */
export const tilt = (yaw: number, lean: number, roll: number) =>
  about(Z, yaw).multiply(about(X, -lean)).multiply(about(Y, roll))

const HANGING = frame(v(0, 0, -1), v(0, -1, 0))
const SHOULDER = JOINTS.shoulder.clone().sub(JOINTS.chest)

interface Turned {
  p: Vector3
  q: Quaternion
}
/** the right arm from the chest: upper arm, forearm, the forearm's turning half, hand. `i`: where its angles start */
function arm(q: Posture, i: number): [Turned, Turned, Turned, Turned] {
  const turn = v(q[i], -q[i + 1], q[i + 2])
  const angle = turn.length()
  const upper = (angle > 1e-6 ? about(turn.divideScalar(angle), angle) : new Quaternion()).multiply(HANGING)
  const way = v(0, 0, 1).applyQuaternion(upper)
  // the shoulder blade slides: forward with an arm that reaches, up with one that is raised
  const shoulder = SHOULDER.clone().add(v(0, 0.035 * Math.max(0, way.y), 0.05 * Math.max(0, way.z + 0.5)))
  const elbow = shoulder.clone().addScaledVector(way, UPPER_ARM)
  const fore = upper.clone().multiply(about(X, q[i + 3]))
  const along = v(0, 0, 1).applyQuaternion(fore)
  const pron = q[i + 4]
  const hand = fore
    .clone()
    .multiply(about(Z, -pron))
    .multiply(THUMB_UP)
    .multiply(about(X, q[i + 5]))
    .multiply(about(Y, -q[i + 6]))
  return [
    { p: shoulder, q: upper },
    { p: elbow, q: fore },
    { p: elbow.clone().addScaledVector(along, FOREARM / 2), q: fore.clone().multiply(about(Z, -pron * TWIST)) },
    { p: elbow.clone().addScaledVector(along, FOREARM), q: hand },
  ]
}

/** the trunk and the arms, the feet's middle at `foot`; `up`: the body higher by that much */
export function stand(q: Posture, foot: Vector3, up = 0): Frames {
  const f = {} as Frames
  const [hips, lean, roll] = [q[AT.hips], q[AT.lean], q[AT.roll]]
  const low = tilt(hips, lean * 0.5, roll * 0.35)
  const high = tilt(q[AT.chest], lean, roll)
  const mid = low.clone().slerp(high, 0.5)
  const from = (at: Turned, a: Vector3, b: Vector3) => at.p.clone().add(b.clone().sub(a).applyQuaternion(at.q))
  f.pelvis = { p: foot.clone().add(v(q[AT.side], -0.24 * lean, JOINTS.pelvis.z + SOLE - q[AT.sink] + up)), q: low }
  f.spine = { p: from(f.pelvis, JOINTS.pelvis, JOINTS.spine), q: mid }
  f.chest = { p: from(f.spine, JOINTS.spine, JOINTS.chest), q: high }
  f.neck = { p: from(f.chest, JOINTS.chest, JOINTS.neck), q: high }
  for (const s of ['R', 'L'] as const) {
    const parts = arm(q, s === 'R' ? AT.fwd : AT.fwdL)
    for (const [i, b] of (['arm', 'fore', 'twist', 'hand'] as const).entries()) {
      const { p, q: t } = s === 'R' ? parts[i] : mirrored(parts[i])
      if (b === 'arm') f[`cap${s}`] = { p: p.clone(), q: capOf(REST[`arm${s}`].q, t) }
      f[`${b}${s}`] = { p: p.applyQuaternion(high).add(f.chest.p), q: t.premultiply(high) }
    }
    const cap = f[`cap${s}`]
    cap.p.copy(f[`arm${s}`].p)
    cap.q.premultiply(high)
  }
  return f
}

/** the racket in the hand: the middle of its blade, where its forehand side looks, where it points */
export function racketOf(f: Frames): { at: Vector3; face: Vector3; tip: Vector3 } {
  const { p, q } = f.handR
  return {
    at: BLADE.clone().applyQuaternion(q).add(p),
    face: v(0, 1, 0).applyQuaternion(q),
    tip: v(0, 0, 1).applyQuaternion(HOLD).applyQuaternion(q),
  }
}
/** the hollow of the free hand, where a ball lies */
export const palmOf = (f: Frames): { at: Vector3; up: Vector3 } => {
  const up = v(0, 1, 0).applyQuaternion(f.handL.q)
  return { at: v(0, 0.03, 0.085).applyQuaternion(f.handL.q).add(f.handL.p), up }
}

/** what a posture must do, and how closely (`near`: metres, `true`: how far a direction may be off) */
export interface Aim {
  foot: Vector3
  blade?: { at: Vector3; near: number }
  face?: { way: Vector3; near: number }
  tip?: { way: Vector3; near: number }
  elbow?: { at: Vector3; near: number }
  /** the free hand's palm, turned up, under a ball */
  palm?: { at: Vector3; near: number }
  /** the table's edge: `y` of the end line, `x` of its two sides; the racket stays above it, the feet before it */
  table?: { y: number; x: [number, number]; z: number }
}

/** how freely each number leaves the posture asked for: about one standard deviation */
const EASE: Partial<Record<Joint, number>> = {
  hips: 0.12,
  chest: 0.16,
  lean: 0.13,
  roll: 0.1,
  sink: 0.05,
  side: 0.05,
  fwd: 0.5,
  out: 0.35,
  spin: 0.5,
  elbow: 0.32,
  pron: 0.45,
  ext: 0.16,
  thumb: 0.11,
  x: 0.2,
  y: 0.18,
}
const FREE: Partial<Record<Joint, number>> = {
  fwdL: 0.5,
  outL: 0.4,
  spinL: 0.5,
  elbowL: 0.5,
  pronL: 0.6,
  extL: 0.3,
  thumbL: 0.15,
}

const away = (p: Vector3, a: Vector3, b: Vector3) => {
  const way = b.clone().sub(a)
  const u = clamp(p.clone().sub(a).dot(way) / way.lengthSq(), 0, 1)
  return p.distanceTo(a.clone().addScaledVector(way, u))
}

/** how far a posture is from what is asked, one number per demand, each about 1 when it is just missed */
function misses(q: Posture, aim: Aim): number[] {
  const f = stand(q, aim.foot.clone().add(v(q[AT.x], q[AT.y], 0)))
  const out: number[] = []
  const place = (p: Vector3, want: { at: Vector3; near: number }) => {
    out.push((p.x - want.at.x) / want.near, (p.y - want.at.y) / want.near, (p.z - want.at.z) / want.near)
  }
  const r = racketOf(f)
  if (aim.blade) place(r.at, aim.blade)
  if (aim.face) place(r.face, { at: aim.face.way, near: aim.face.near })
  if (aim.tip) place(r.tip, { at: aim.tip.way, near: aim.tip.near })
  if (aim.elbow) place(f.foreR.p, aim.elbow)
  if (aim.palm) {
    const { at, up } = palmOf(f)
    place(at, aim.palm)
    place(up, { at: Z, near: 0.12 })
  }
  // nothing goes through the body
  const clear = (p: Vector3, d: number) => out.push(Math.max(0, d - away(p, f.pelvis.p, f.neck.p)) / 0.012)
  clear(f.foreR.p, 0.17)
  clear(f.twistR.p, 0.18)
  clear(f.handR.p, 0.19)
  clear(r.at, 0.21)
  if (aim.table) {
    const { x, y, z } = aim.table
    const over = Math.min(r.at.y - (y - 0.08), r.at.x - (x[0] - 0.08), x[1] + 0.08 - r.at.x)
    // out of the table by the shorter way: up, or back
    out.push(Math.max(0, Math.min(over, z + 0.07 - r.at.z)) / 0.01)
    const beside = Math.max(x[0] - aim.foot.x - q[AT.x], aim.foot.x + q[AT.x] - x[1], 0)
    out.push(Math.max(0, aim.foot.y + q[AT.y] - (y - 0.2) - 2 * beside) / 0.02)
  }
  return out
}

/** solves `a x = b` for a small positive matrix, in place */
function solved(a: number[][], b: number[]): number[] {
  const n = b.length
  for (let i = 0; i < n; i++)
    for (let r = i + 1; r < n; r++) {
      const k = a[r][i] / a[i][i]
      if (!k) continue
      for (let c = i; c < n; c++) a[r][c] -= k * a[i][c]
      b[r] -= k * b[i]
    }
  for (let i = n - 1; i >= 0; i--) {
    for (let c = i + 1; c < n; c++) b[i] -= a[i][c] * b[c]
    b[i] /= a[i][i]
  }
  return b
}

/** The posture nearest to `wanted` that does what `aim` asks, every joint within its limits (Levenberg-Marquardt).
 * `moves`: the feet may move too; `free`: only the free arm is looked for. */
export function settle(wanted: Posture, aim: Aim, { moves = false, free = false, start = wanted } = {}): Posture {
  const ease = Object.entries(free ? FREE : EASE)
    .map(([k, s]) => ({ i: AT[k as Joint], s }))
    .filter(({ i }) => moves || i < AT.x)
  let q = within(start)
  const all = (p: Posture) => [...misses(p, aim), ...ease.map(({ i, s }) => (p[i] - wanted[i]) / s)]
  const cost = (r: number[]) => r.reduce((s, x) => s + x * x, 0)
  let now = all(q)
  let best = cost(now)
  let damp = 0.01
  for (let step = 0; step < 40; step++) {
    const slope = ease.map(({ i }) => {
      const p = [...q]
      p[i] += 1e-4
      return all(p).map((x, k) => (x - now[k]) / 1e-4)
    })
    const down = slope.map((s) => -s.reduce((sum, x, k) => sum + x * now[k], 0))
    // a joint at its limit that is pushed further stays there
    const stuck = ease.map(({ i }, c) => (down[c] > 0 ? q[i] >= LIMITS[i][1] - 1e-9 : q[i] <= LIMITS[i][0] + 1e-9))
    let better = false
    for (let k = 0; k < 6 && !better; k++) {
      const m = slope.map((a, r) =>
        slope.map((b, c) => {
          if (stuck[r] || stuck[c]) return r === c ? 1 : 0
          return a.reduce((sum, x, j) => sum + x * b[j], 0) * (r === c ? 1 + damp : 1)
        }),
      )
      const by = solved(
        m,
        down.map((x, c) => (stuck[c] ? 0 : x)),
      )
      const p = [...q]
      ease.forEach(({ i }, c) => (p[i] = clamp(p[i] + clamp(by[c], -0.5, 0.5), ...LIMITS[i])))
      const then = all(p)
      const c = cost(then)
      if (c < best) {
        better = best - c > 1e-5 * best
        q = p
        now = then
        best = c
        damp = Math.max(1e-6, damp * 0.2)
        if (!better) return q
      } else damp = Math.max(1e-4, damp * 8)
    }
    if (!better) break
  }
  return q
}
