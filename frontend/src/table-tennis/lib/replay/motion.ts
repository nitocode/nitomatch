// How a player moves through a rally: a whole body at any moment, from the little the analysis knows of it.
//
// Known, and followed: where the player stands (their track), when and where the racket meets the ball, the kind and the
// side of the stroke, the racket hand, how the ball leaves. Everything else is made up to be likely: the limbs, the
// gestures (strokes.ts), the steps. The body moves by its joints (body.ts), from one posture to the next. It is a
// function of the time alone, so that a rally can be stopped, slowed down or played backwards.
//
// Everything here is in the player's own space (`Home`): they are a right-hander who faces +y.
import { Quaternion, Vector3 } from 'three'
import type { Hand, Kind, MatchPoint } from '../api'
import { HEIGHT, LENGTH, NET_Y, WIDTH } from '../table'
import { type Aim, AT, JOINT_COUNT, type Joint, palmOf, type Posture, settle, stand, tilt, within } from './body'
import { type Flight, RADIUS, TOSS_S } from './flight'
import { blur, clamp, Curves, type Key, median, mix, smooth } from './keys'
import { ANKLE, bend, BLADE_THICK, FOOT, frame, type Frames, JOINTS, left, SHIN, THIGH } from './rig'
import { AT_EASE, gesture, READY, SERVE_WAIT, type StrokeSide } from './strokes'

export type Place = (t: number) => [number, number] | null

/** a player's own space: turned to face the net from their end, mirrored when they are left-handed */
export class Home {
  readonly fx: number
  readonly fy: number
  constructor(end: number, hand: Hand) {
    this.fy = end === 0 ? 1 : -1
    this.fx = this.fy * (hand === 'left' ? -1 : 1)
  }
  enter = (x: number, y: number, z: number) => new Vector3(this.fx * (x - WIDTH / 2), this.fy * (y - NET_Y), z + HEIGHT)
  way = (x: number, y: number, z: number) => new Vector3(this.fx * x, this.fy * y, z)
}

interface Stroke {
  t: number
  kind: Kind
  side: StrokeSide
  /** the first event of the rally, a serve that was seen: the ball is tossed before it */
  tossed: boolean
  ball: Vector3
  /** the way the ball leaves */
  out: Vector3
  /** the body at the contact */
  hit: Posture
}

const v = (x: number, y: number, z: number) => new Vector3(x, y, z)
const UP = v(0, 0, 1)
const turned = (p: Vector3, angle: number) => p.clone().applyAxisAngle(UP, angle)

const DT = 1 / 60
const LEG = (THIGH + SHIN) * 0.985
const EDGE = { y: -NET_Y, x: [-WIDTH / 2, WIDTH / 2] as [number, number], z: HEIGHT }

/** A stroke runs up the body: the hips turn first, then the shoulders, the arm, the forearm, and the wrist comes last.
 * How much of a stroke's time each number is ahead (below 0) or behind. */
const CHAIN: number[] = (() => {
  const c = Array<number>(JOINT_COUNT).fill(0)
  const set = (by: number, ...names: Joint[]) => names.forEach((n) => (c[AT[n]] = by))
  set(-0.2, 'hips', 'side', 'sink')
  set(-0.1, 'chest', 'lean', 'roll')
  set(0.06, 'elbow')
  set(0.14, 'spin', 'pron')
  set(0.2, 'ext', 'thumb')
  return c
})()
const late = (by: number) => CHAIN.map((c) => c * by)
const blend = (a: Posture, b: Posture, u: number) => a.map((x, i) => mix(x, b[i], u))

/** a number between -1 and 1 that looks drawn at random, always the same for the same `x` */
const chance = (x: number) => 2 * ((((Math.sin(x * 127.1 + 311.7) * 43758.5453) % 1) + 1) % 1) - 1
/** no two strokes are quite alike: a posture a few degrees off, always the same way for the same `seed` */
const varied = (q: Posture, seed: number, by: number): Posture =>
  q.map((x, i) => (i < AT.sink || (i >= AT.fwd && i <= AT.thumbL) ? x + by * chance(seed + 7.3 * i) : x))

/** the side of a stroke that was not read: the one that suits where the ball is */
const likely = (across: number): StrokeSide => (across > 0.15 ? 'forehand' : 'backhand')

export interface Body {
  frames: Frames
  /** the middle of the free hand's palm, where the ball lies before a serve */
  palm: Vector3
}

interface Foot {
  x: number
  y: number
  z: number
  yaw: number
}

export class Motion {
  readonly home: Home
  private strokes: Stroke[]
  private t0: number
  private roots: { x: number[]; y: number[] }
  private curves: Curves
  private feet: [Foot[], Foot[]]
  /** when the other player strikes: the split step */
  private splits: number[]

  constructor(
    point: MatchPoint,
    private flight: Flight,
    end: number,
    hand: Hand,
    place: Place,
    span: [number, number],
  ) {
    this.home = new Home(end, hand)
    this.t0 = span[0]
    const stood = this.stood(place, end, span)
    this.strokes = this.read(point, end, stood)
    this.splits = point.path.filter((s) => s.kind !== 'bounce' && s.end !== end).map((s) => s.t)
    this.roots = stood
    this.roots = this.walk(stood)
    this.curves = new Curves(this.keys(span, point), span[0], span[1], 0.02)
    this.feet = this.step()
  }

  /** the track, in the player's space, one place every DT: what was read wrong for a moment left out, then smoothed */
  private stood(place: Place, end: number, [t0, t1]: [number, number]) {
    const n = Math.ceil((t1 - t0) / DT) + 1
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < n; i++) {
      const at = place(t0 + i * DT) ?? [WIDTH / 2, end === 0 ? -0.7 : LENGTH + 0.7]
      const p = this.home.enter(at[0], at[1], 0)
      x.push(p.x)
      y.push(p.y)
    }
    const clean = (r: number[]) => blur(median(r, 9), DT, 0.15)
    return { x: clean(x), y: clean(y) }
  }

  private read(point: MatchPoint, end: number, stood: { x: number[]; y: number[] }): Stroke[] {
    const out: Stroke[] = []
    point.path.forEach((s, i) => {
      if (s.kind === 'bounce' || s.end !== end) return
      const hit = point.hits.find((h) => Math.abs(h.t - s.t) < 0.06)
      const ball = this.home.enter(...s.p)
      const k = clamp(Math.round((s.t - this.t0) / DT), 0, stood.x.length - 1)
      const kind = hit?.kind ?? (s.kind === 'serve' ? 'serve' : 'stroke')
      const left = this.flight.leaving(i)
      const way = left ? this.home.way(...left) : v(-0.3 * ball.x, 1, 0.1)
      if (way.y < 0.1) way.y = 0.1
      out.push({
        t: s.t,
        kind,
        side: hit?.stroke ?? (kind === 'serve' ? 'forehand' : likely(ball.x - stood.x[k])),
        tossed: i === 0 && s.kind === 'serve',
        ball,
        out: way.normalize(),
        hit: READY,
      })
    })
    return out
  }

  /** what a stroke asks of the body: the blade on the ball, looking where it goes */
  private aim(s: Stroke): Aim {
    const g = gesture(s.kind, s.side)
    const face = v(s.out.x, s.out.y, 0)
      .normalize()
      .multiplyScalar(Math.cos(g.tilt))
      .addScaledVector(UP, Math.sin(g.tilt))
    const at = s.ball.clone().addScaledVector(face, -(RADIUS + BLADE_THICK / 2))
    const tip = g.tip.clone()
    tip.addScaledVector(face, -tip.dot(face)).normalize()
    return {
      foot: this.root(s.t).setZ(this.spring(s.t)),
      blade: { at, near: 0.0015 },
      face: { way: s.side === 'forehand' ? face : face.negate(), near: 0.12 },
      tip: { way: tip, near: 0.5 },
      table: EDGE,
    }
  }

  /** where the feet are centred: the track, moved as little as needed for every stroke to be played in balance */
  private walk(stood: { x: number[]; y: number[] }) {
    const n = stood.x.length
    const keys: Key[] = this.strokes.map((s) => {
      s.hit = settle(gesture(s.kind, s.side).hit, this.aim(s), { moves: true })
      const moved = [s.hit[AT.x], s.hit[AT.y]]
      s.hit[AT.x] = s.hit[AT.y] = 0
      return { t: s.t, v: moved }
    })
    // from one stroke to the next the correction glides; it comes in before the first one and goes after the last
    if (keys.length) {
      keys.unshift({ t: keys[0].t - 1.1, v: keys[0].v.map((c) => c * 0.6) })
      keys.push({ t: keys[keys.length - 1].t + 1.2, v: keys[keys.length - 1].v.map((c) => c * 0.4) })
    }
    const moved = keys.length ? new Curves(keys, this.t0, this.t0 + n * DT, 0.05) : null
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < n; i++) {
      const [dx, dy] = moved?.at(this.t0 + i * DT) ?? [0, 0]
      x.push(stood.x[i] + dx)
      // no nearer than the table's edge, except beside it
      const beside = smooth((Math.abs(x[i]) - WIDTH / 2 - 0.1) / 0.35)
      y.push(Math.min(stood.y[i] + dy, mix(-NET_Y - 0.2, -NET_Y + 0.6, beside)))
    }
    return { x: blur(x, DT, 0.08), y: blur(y, DT, 0.08) }
  }

  private sample(r: number[], t: number): number {
    const k = clamp((t - this.t0) / DT, 0, r.length - 1.001)
    const i = Math.floor(k)
    return mix(r[i], r[i + 1] ?? r[i], k - i)
  }
  /** where the player is on the floor, in their space */
  root(t: number): Vector3 {
    return v(this.sample(this.roots.x, t), this.sample(this.roots.y, t), 0)
  }

  /** the postures the body goes through, stroke after stroke */
  private keys([t0, t1]: [number, number], point: MatchPoint): Key[] {
    const keys: Key[] = []
    const add = (t: number, q: Posture, more: Omit<Key, 't' | 'v'> = {}) => {
      if (!keys.length || t > keys[keys.length - 1].t + 0.02) keys.push({ t, v: q, ...more })
    }
    const first = this.strokes[0]
    if (!first?.tossed) add(t0 - 1, varied(READY, t0, 0.03))
    this.strokes.forEach((s, i) => {
      const before = i ? s.t - this.strokes[i - 1].t : 9
      const after = i + 1 < this.strokes.length ? this.strokes[i + 1].t - s.t : 9
      this.play(s, before, after, add)
    })
    const over = Math.max(point.t1, this.strokes[this.strokes.length - 1]?.t ?? 0)
    add(over + 0.6, READY)
    add(over + 1.5, AT_EASE)
    add(Math.max(t1, over + 1.5) + 1, AT_EASE)
    return keys
  }

  /** one stroke: the backswing, the contact, the follow-through, then back to the ready stance. `before`, `after`: the
   * seconds since the player's last stroke and to the next one */
  private play(s: Stroke, before: number, after: number, add: (t: number, q: Posture, more?: Partial<Key>) => void) {
    const g = gesture(s.kind, s.side)
    // the feet are settled now: the last centimetres are for the trunk and the arm
    s.hit = settle(s.hit, this.aim(s))
    // the gesture is bent the way the contact had to be, and stays off the body and the table
    const near = (model: Posture, t: number, size: number, seed: number) => {
      const bent = model.map((x, i) => x + (s.hit[i] - g.hit[i]) * (i < AT.fwd ? 0.8 : 0.6))
      const q = varied(within(blend(s.hit, bent, size)), s.t + seed, 0.03)
      return settle(q, { foot: this.root(t).setZ(this.spring(t)), table: EDGE })
    }
    // in a hurry a player shortens the backswing, not the stroke
    const lead = g.lead * clamp(before / 0.75, 0.6, 1)
    const swing = g.through * clamp(after / 0.7, 0.7, 1)
    const back = near(g.back, s.t - lead, clamp(before / 0.65, 0.45, 1), 1)
    if (s.tossed) this.toss(s, add)
    else {
      const early = 0.34 * clamp(before / 0.9, 0.5, 1)
      const loads = g.load && before > 1
      add(s.t - lead - early - (loads ? 0.12 : 0), varied(READY, s.t, 0.04))
      if (loads) add(s.t - lead - 0.2, near(g.load!, s.t - lead - 0.2, 1, 5), { shift: late(0.15) })
    }
    add(s.t - lead, back, { shift: late(lead) })
    add(s.t, s.hit, { sharp: true })
    add(s.t + swing, near(g.follow, s.t + swing, clamp(after / 0.55, 0.55, 1), 2), { shift: late(swing) })
    // the racket always comes back in front, if only for an instant: from a forehand to a backhand it turns over there
    add(s.t + swing + clamp((after - swing) * 0.42, 0.12, 0.42), varied(READY, s.t + 3, 0.04))
  }

  /** before a serve: the ball lies on the open hand, goes up, and the hand gets out of its way */
  private toss(s: Stroke, add: (t: number, q: Posture) => void) {
    const wait = SERVE_WAIT[s.side].map((x, i) =>
      i < AT.fwd ? x + 0.6 * (s.hit[i] - gesture('serve', s.side).hit[i]) : x,
    )
    const t = s.t - TOSS_S
    const under = s.ball.clone().add(v(-0.03, 0.02, -0.03))
    const hand = (up: number) =>
      settle(
        within(wait),
        { foot: this.root(t).setZ(this.spring(t)), palm: { at: under.clone().add(v(0, 0, up)), near: 0.01 } },
        { free: true },
      )
    const rest = hand(0)
    add(this.t0 - 1, rest)
    add(t - 0.45, rest)
    add(t - 0.17, hand(-0.09))
    add(t, rest)
    add(t + 0.13, hand(0.13))
  }

  /** how much higher than standing still the body is: on their toes between the strokes, and a small hop when the other
   * player strikes, to land as the ball comes */
  private spring(t: number): number {
    let up = 0
    for (const s of this.splits) {
      const d = t - s
      if (Math.abs(d) < 0.36) up += 0.028 * bump((d + 0.08) / 0.17) - 0.04 * bump((d - 0.14) / 0.2)
    }
    return up
  }

  /** The steps: each foot stays where it is put until the body has moved away from it, then steps where the body will
   * be. One at a time, unless the player is late. */
  private step(): [Foot[], Foot[]] {
    const n = this.roots.x.length
    const wanted = (side: 1 | -1, t: number): Foot => {
      const q = this.curves.at(t)
      const root = this.root(t)
      const [yaw, back] = [q[AT.hips] * 0.4, q[AT.stagger]]
      const at = turned(v((side * q[AT.width]) / 2, back * (side > 0 ? -0.6 : 0.4), 0), yaw)
      return { x: root.x + at.x, y: root.y + at.y, z: 0, yaw: yaw - side * mix(0.12, 0.34, q[AT.alert]) }
    }
    const sides = [1, -1] as const
    const on = sides.map((s) => wanted(s, this.t0))
    const air: ({ from: Foot; to: Foot; t: number; for: number } | null)[] = [null, null]
    const out: [Foot[], Foot[]] = [[], []]
    for (let i = 0; i < n; i++) {
      const t = this.t0 + i * DT
      const late = sides.map((s, k) => {
        const w = wanted(s, t + 0.16)
        return Math.hypot(w.x - on[k].x, w.y - on[k].y) + 0.12 * Math.abs(w.yaw - on[k].yaw)
      })
      const next = late[0] > late[1] ? 0 : 1
      for (const k of [next, 1 - next]) {
        const other = air[1 - k]
        if (air[k] || late[k] < 0.1 || (other && late[k] < 0.26)) continue
        const lasts = clamp(0.27 - late[k] * 0.25, 0.15, 0.25)
        air[k] = { from: on[k], to: wanted(sides[k], t + lasts + 0.1), t, for: lasts }
      }
      for (const k of [0, 1]) {
        const a = air[k]
        if (a) {
          const u = (t - a.t) / a.for
          const e = smooth(u)
          const far = Math.hypot(a.to.x - a.from.x, a.to.y - a.from.y)
          on[k] = {
            x: mix(a.from.x, a.to.x, e),
            y: mix(a.from.y, a.to.y, e),
            z: u < 1 ? Math.sin(Math.PI * clamp(u, 0, 1)) * clamp(0.02 + far * 0.12, 0, 0.09) : 0,
            yaw: mix(a.from.yaw, a.to.yaw, e),
          }
          if (u >= 1) air[k] = null
        }
        out[k].push(on[k])
      }
    }
    return out
  }
  private foot(k: number, t: number): Foot {
    const s = this.feet[k]
    const at = clamp((t - this.t0) / DT, 0, s.length - 1.001)
    const i = Math.floor(at)
    const [a, b, u] = [s[i], s[i + 1] ?? s[i], at - i]
    return { x: mix(a.x, b.x, u), y: mix(a.y, b.y, u), z: mix(a.z, b.z, u), yaw: mix(a.yaw, b.yaw, u) }
  }

  /** what the player looks at: the ball over a few tenths of a second, else the other player */
  private watched(t: number): Vector3 {
    const sum = v(0, 0, 0)
    let all = 0
    for (let k = -8; k <= 8; k++) {
      const w = bump(k / 9)
      const b = this.flight.at(t + k * 0.025)
      sum.addScaledVector(b ? this.home.enter(...b.p) : v(0, 1.2, 1.1), w)
      all += w
    }
    return sum.divideScalar(all)
  }

  /** the posture at `t`: the gestures, and what a body that lives adds to them, which leaves the contacts alone */
  private posture(t: number): Posture {
    const q = this.curves.at(t)
    let calm = 1
    for (const s of this.strokes) calm = Math.min(calm, smooth(Math.abs(t - s.t) / 0.3))
    if (this.strokes[0]?.tossed && t < this.strokes[0].t) calm = 0
    const wave = (hz: number, at: number) => calm * Math.sin(2 * Math.PI * hz * t + at)
    q[AT.lean] += 0.014 * wave(0.31, 0) + 0.01 * wave(0.83, 1)
    q[AT.chest] += 0.02 * wave(0.47, 2) + 0.012 * wave(1.13, 0.5)
    q[AT.side] += q[AT.alert] * (0.013 * wave(0.71, 1.3) + 0.007 * wave(1.37, 0.2))
    q[AT.elbow] += 0.03 * wave(0.59, 0.7)
    q[AT.elbowL] += 0.04 * wave(0.53, 2.1)
    q[AT.sink] -= q[AT.alert] * 0.006 * wave(1.7, 0)
    // leaning into a run
    const push = this.root(t + 0.12).x + this.root(t - 0.12).x - 2 * this.root(t).x
    q[AT.roll] += calm * clamp((push / 0.0144) * 0.02, -0.12, 0.12)
    return within(q)
  }

  /** the whole body at `t` */
  at(t: number): Body {
    const q = this.posture(t)
    const f = stand(q, this.root(t).setZ(this.spring(t)))

    // the head turns to the ball, as far as a neck can
    // a ball that went past is not looked for behind
    const eyes = this.watched(t)
      .sub(f.neck.p)
      .add(v(0, 0, -0.12))
    eyes.y = Math.max(eyes.y, 0.45)
    const aside = clamp(Math.atan2(-eyes.x, eyes.y) - q[AT.chest], -1.15, 1.15) + q[AT.chest]
    const down = clamp(-Math.atan2(eyes.z, Math.hypot(eyes.x, eyes.y)), -0.3, 0.6)
    const look = tilt(aside, down, 0)
    f.neck.q = f.chest.q.clone().slerp(look, 0.45)
    f.head = { p: f.neck.p.clone().add(JOINTS.head.clone().sub(JOINTS.neck).applyQuaternion(f.neck.q)), q: look }

    for (const k of [0, 1] as const) this.leg(f, k, this.foot(k, t), f.pelvis.q)
    const { at, up } = palmOf(f)
    return { frames: f, palm: at.addScaledVector(up, RADIUS - 0.004) }
  }

  private leg(f: Frames, k: 0 | 1, foot: Foot, hips: Quaternion) {
    const s = k ? 'L' : 'R'
    const on = (p: Vector3) => (k ? left(p) : p)
    const hip = f.pelvis.p.clone().add(on(JOINTS.hip).clone().sub(JOINTS.pelvis).applyQuaternion(hips))
    const flat = new Quaternion().setFromAxisAngle(UP, foot.yaw)
    const toe = v(foot.x, foot.y, foot.z).add(v(0, FOOT * 0.5, 0).applyQuaternion(flat))
    // the heel rises when the leg is too short, and a little as the foot leaves the floor
    const lifted = (a: number) => {
      const q = flat.clone().multiply(new Quaternion().setFromAxisAngle(v(1, 0, 0), -a))
      return { q, p: toe.clone().add(v(0, -FOOT, ANKLE).applyQuaternion(q)) }
    }
    const least = clamp(foot.z * 4, 0, 0.28)
    let at = lifted(least)
    if (at.p.distanceTo(hip) > LEG) {
      let [low, high] = [least, 0.8]
      for (let i = 0; i < 9; i++) {
        const mid = (low + high) / 2
        if (lifted(mid).p.distanceTo(hip) > LEG) low = mid
        else high = mid
      }
      at = lifted(high)
    }
    const ankle = at.p
    if (ankle.distanceTo(hip) > LEG) ankle.sub(hip).setLength(LEG).add(hip)
    const pole = v((k ? -1 : 1) * 0.32, 1, 0).applyAxisAngle(UP, foot.yaw)
    const knee = bend(hip, ankle, THIGH, SHIN, pole)
    f[`thigh${s}`] = { p: hip, q: frame(knee.clone().sub(hip), pole) }
    f[`shin${s}`] = { p: knee, q: frame(ankle.clone().sub(knee), pole) }
    f[`foot${s}`] = { p: ankle, q: at.q }
    // the toes stay flat on the floor under a heel that rises
    f[`toe${s}`] = { p: toe.setZ(foot.z + ANKLE), q: flat }
  }
}

/** a smooth bump, 1 at 0 and 0 from -1 and 1 on */
const bump = (u: number) => (Math.abs(u) >= 1 ? 0 : (1 - u * u) ** 2)
