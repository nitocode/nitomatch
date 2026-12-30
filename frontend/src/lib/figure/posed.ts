// The figure on a body that was measured: 17 keypoints in metres per picture (COCO's, see lib/replay.ts), from one
// camera. It says how the figure stands; how thick, how long and how dressed it is stays the figure's.
//
// One camera sees neither how deep a limb goes nor how the hand turns. What is not measured is made likely here: a
// limb seen shorter than it is goes on ahead of the body, a trunk seen from its side turns the racket shoulder back,
// the racket follows the forearm and points at the shuttle as it is hit, the eyes follow the shuttle.
//
// Everything is worked out once for the whole moment, then read at any time. It is in the player's own space: the
// scene's, divided by their size, and seen in a mirror for a left-hander (the figure holds its racket in the right hand).
import { Matrix4, Quaternion, Vector3 } from 'three'
import { type Foot, LEG, leg } from './legs'
import {
  ANKLE,
  bend,
  capOf,
  FOOT,
  FOREARM,
  frame,
  type Frames,
  HELD,
  HOLD,
  JOINTS,
  left,
  mirrored,
  REST,
  SHIN,
  THIGH,
  THUMB_UP,
  TWIST,
  twistOf,
  UPPER_ARM,
} from './rig'

export interface Contact {
  /** the picture, a whole number or not */
  at: number
  /** the shuttle then */
  shuttle: Vector3 | null
  /** which shoulder goes ahead before it */
  backhand: boolean
  /** struck with both hands on the racket */
  both?: boolean
}
export interface Measured {
  /** 17 x 3 metres per picture, null when the player is not known */
  joints: (Float32Array | null)[]
  fps: number
  /** where the net is: 1 up the court (+y), -1 down */
  facing: 1 | -1
  leftHanded: boolean
  /** the camera that filmed, null when nothing hides a depth (a body that was not filmed) */
  eye: Vector3 | null
  contacts: Contact[]
  /** the shuttle, or the ball, at each picture */
  shuttle: (Vector3 | null)[]
  /** from the hand to the middle of the strings (m) */
  reach?: number
  /** the free hand takes the racket when it is seen next to the other one (tennis) */
  joined?: boolean
}

const v = (x = 0, y = 0, z = 0) => new Vector3(x, y, z)
const UP = v(0, 0, 1)
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))
const smooth = (u: number) => {
  const x = clamp(u, 0, 1)
  return x * x * (3 - 2 * x)
}
const about = (axis: Vector3, angle: number) => new Quaternion().setFromAxisAngle(axis, angle)
const middle = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(0.5)

const SHOULDERS = JOINTS.shoulder.x * 2
const HIPS = JOINTS.hip.x * 2
/** from the hips' middle to the shoulders' */
const TRUNK = JOINTS.shoulder.z - JOINTS.hip.z
/** a limb seen this much shorter than it is may only be measured short: no depth is made up for it */
const SLACK = 1.12
/** a foot steps when what was measured leaves it by more than this (m): below, it is noise */
const STILL = 0.1

/** a hand of the left side on a handle */
const HOLD_LEFT = mirrored({ p: new Vector3(), q: HOLD }).q.invert()

/** a posture, before it is put on the figure: directions and places, all of them safe to blend */
interface Pose {
  hips: Vector3
  /** which way the hips and the shoulders look, level with the floor */
  low: Vector3
  high: Vector3
  /** from the hips to the shoulders */
  trunk: Vector3
  arms: [Vector3, Vector3][]
  feet: { at: Vector3; way: Vector3; knee: Vector3 }[]
  eyes: Vector3
}
const vectors = (p: Pose): Vector3[] => [
  p.hips,
  p.low,
  p.high,
  p.trunk,
  ...p.arms.flat(),
  ...p.feet.flatMap((f) => [f.at, f.way, f.knee]),
  p.eyes,
]
const copy = (p: Pose): Pose => ({
  hips: p.hips.clone(),
  low: p.low.clone(),
  high: p.high.clone(),
  trunk: p.trunk.clone(),
  arms: p.arms.map(([a, b]) => [a.clone(), b.clone()]),
  feet: p.feet.map((f) => ({ at: f.at.clone(), way: f.way.clone(), knee: f.knee.clone() })),
  eyes: p.eyes.clone(),
})

export class Posed {
  /** how tall the player is beside the figure */
  readonly size: number
  /** the scene, from the player's space */
  readonly mirror: 1 | -1
  private poses: (Pose | null)[]
  /** `face`: the side of the strings that looks across the net, chosen once for the whole stroke */
  private contacts: (Contact & { face?: 1 | -1 })[]
  private facing: Vector3
  /** how the racket hand is turned at each picture, once all of them are known */
  private hands: (Quaternion | null)[] | null = null
  /** how much the free hand holds the racket at each picture, 0 to 1 */
  private holds: number[]

  constructor(private from: Measured) {
    this.mirror = from.leftHanded ? -1 : 1
    this.size = sizeOf(from.joints)
    this.facing = v(0, from.facing, 0)
    this.contacts = from.contacts.map((c) => ({ ...c, shuttle: c.shuttle && this.enter(c.shuttle) }))
    const eye = from.eye && this.enter(from.eye)
    const bodies = from.joints.map((j) => j && this.body(j))
    const turns = this.turns(bodies)
    this.holds = this.held(bodies)
    this.poses = bodies.map((b, i) => b && this.read(b, turns[i], eye, i))
    this.stand()
    this.follow()
    this.poses = this.calm(this.poses)
    for (const c of this.contacts) this.at(c.at)
    const hands = this.poses.map((_, i) => this.at(i)?.handR.q ?? null)
    this.hands = steady(hands, 0.025 * from.fps)
  }

  /** a place of the scene in the player's space */
  private enter(p: Vector3): Vector3 {
    return v(p.x * this.mirror, p.y, p.z).divideScalar(this.size)
  }

  private body(j: Float32Array): Vector3[] {
    const out = Array.from({ length: 17 }, (_, k) => this.enter(v(j[k * 3], j[k * 3 + 1], j[k * 3 + 2])))
    // in a mirror the left is the right
    if (this.mirror < 0) for (let k = 1; k < 17; k += 2) [out[k], out[k + 1]] = [out[k + 1], out[k]]
    return out
  }

  /** The two hands on the racket: where they are seen together, and about a contact known to be two-handed. */
  private held(bodies: (Vector3[] | null)[]): number[] {
    const { fps, joined } = this.from
    const row = bodies.map((b, i) => {
      if (!joined || !b) return 0
      let near = 1 - smooth((b[9].distanceTo(b[10]) - 0.2) / 0.16)
      for (const c of this.contacts) {
        const d = (i - c.at) / fps
        if (Math.abs(d) > 0.45) continue
        // a stroke of one hand lets go of it
        const about = d < 0 ? smooth(1.6 + d / 0.2) : smooth(1.5 - d / 0.2)
        near += ((c.both ? 1 : 0) - near) * about
      }
      return near
    })
    return blur(row, 0.04 * fps)
  }

  /** Which way the hips and the shoulders look at each picture, in radians from the net, to the left above 0. Seen
   * narrower than they are, they are turned aside: the racket shoulder goes back, or ahead before a backhand. */
  private turns(bodies: (Vector3[] | null)[]): [number, number][] {
    const { facing, fps } = this.from
    const one = (b: Vector3[], i: number, r: number, l: number, wide: number): number => {
      const across = b[r].clone().sub(b[l]).setZ(0).multiplyScalar(facing)
      const hidden = Math.sqrt(Math.max(0, wide * wide - (across.length() * SLACK) ** 2))
      const next = this.contacts.find((c) => c.at > i - 0.1 * fps && c.at < i + 0.7 * fps)
      // to the net's side: nothing says which way, the body mostly faces it
      const x = across.x + 0.45 * hidden
      const y = across.y + (next?.backhand ? 0.5 : -0.5) * hidden * (next ? 1 : 0.4)
      return Math.atan2(y, x)
    }
    const raw = bodies.map((b, i) => b && [one(b, i, 12, 11, HIPS), one(b, i, 6, 5, SHOULDERS)])
    const out: [number, number][] = []
    for (const k of [0, 1]) {
      // the shortest way round from a picture to the next, then smoothed: a trunk is heavy
      let last = 0
      const row = raw.map((r) => {
        if (r) last += Math.atan2(Math.sin(r[k] - last), Math.cos(r[k] - last))
        return last
      })
      // a whole turn too many is taken off
      const typical = [...row].sort((a, b) => a - b)[row.length >> 1] ?? 0
      const off = 2 * Math.PI * Math.round(typical / (2 * Math.PI))
      blur(row, 0.07 * fps).forEach((x, i) => ((out[i] ??= [0, 0])[k] = x - off))
    }
    // the hips never leave the shoulders by more than a trunk can twist
    return out.map(([low, high]) => [high + clamp(low - high, -0.75, 0.75), high])
  }

  private read(b: Vector3[], [low, high]: [number, number], eye: Vector3 | null, i: number): Pose {
    const look = (a: number) => this.facing.clone().applyAxisAngle(UP, a)
    const [ahead, below] = [look(high), look(low)]
    const right = ahead.clone().cross(UP)
    const [hips, chest] = [middle(b[11], b[12]), middle(b[5], b[6])]
    // along what the camera cannot see
    const depth = eye ? hips.clone().sub(eye).setZ(0).normalize() : null
    /** a limb from `a` to `c`, `long` in truth: what is missing goes the likely way */
    const limb = (a: Vector3, c: Vector3, long: number, likely: Vector3, most = 1): Vector3 => {
      const way = c.clone().sub(a)
      if (depth) {
        const seen = way.length() * SLACK
        const hidden = Math.min(most * long, Math.sqrt(Math.max(0, long * long - seen * seen)))
        const sign = depth.dot(likely)
        way.addScaledVector(depth, hidden * clamp(sign * 3, -1, 1))
      }
      return way.lengthSq() > 1e-6 ? way.normalize() : likely.clone().normalize()
    }
    const trunk = limb(hips, chest, TRUNK, ahead, 0.55)
    // no further down than a lunge
    if (trunk.z < 0.35) trunk.setZ(0.35).normalize()
    const arms = ([6, 5] as const).map((s, k): [Vector3, Vector3] => {
      const out = right.clone().multiplyScalar(k ? -0.4 : 0.4)
      return [
        limb(b[s], b[s + 2], UPPER_ARM, ahead.clone().add(out)),
        limb(b[s + 2], b[s + 4], FOREARM, ahead.clone().sub(out).addScaledVector(UP, 0.2)),
      ]
    })
    const feet = ([12, 11] as const).map((h, k) => {
      const [hip, knee, ankle] = [b[h], b[h + 2], b[h + 4]]
      const bent = knee.clone().sub(middle(hip, ankle))
      const out = right.clone().multiplyScalar(k ? -0.3 : 0.3)
      // the knee is ahead of the leg, and the foot under it looks where the thigh goes
      const pole = below.clone().multiplyScalar(0.12).addScaledVector(out, 0.12).add(bent)
      const way = below.clone().add(out).addScaledVector(knee.clone().sub(hip).setZ(0), 1.6).setZ(0)
      return { at: ankle.clone(), way: way.normalize(), knee: pole.normalize() }
    })
    return { hips, low: below, high: ahead, trunk, arms, feet, eyes: this.watched(i, chest, ahead) }
  }

  /** the eyes go from a thing to the next in a tenth of a second or so */
  private follow() {
    for (const c of ['x', 'y', 'z'] as const) {
      const row = blur(
        this.poses.map((p) => p?.eyes[c] ?? 0),
        0.09 * this.from.fps,
      )
      this.poses.forEach((p, i) => p && (p.eyes[c] = row[i]))
    }
  }

  /** what the player looks at: the shuttle, else across the net */
  private watched(i: number, chest: Vector3, ahead: Vector3): Vector3 {
    const s = this.from.shuttle[i]
    return (s ? this.enter(s).sub(chest) : ahead.clone().setZ(-0.1)).normalize()
  }

  /** The feet are put on the floor: each stays where it is until the measure really leaves it, then steps to where the
   * measure rests next. */
  private stand() {
    const { fps } = this.from
    for (const k of [0, 1]) {
      const known = this.poses.flatMap((p) => (p ? [p.feet[k]] : []))
      if (!known.length) continue
      const seen = known.map((f) => f.at.clone())
      const last = known.length - 1
      const flat = (i: number, j: number) => {
        const [a, b] = [seen[clamp(i, 0, last)], seen[clamp(j, 0, last)]]
        return Math.hypot(a.x - b.x, a.y - b.y)
      }
      const lift = blur(
        seen.map((p) => Math.max(0, p.z - ANKLE - 0.05)),
        0.04 * fps,
      )
      const on = seen[0].clone()
      let i = 0
      while (i <= last) {
        const ahead = seen[Math.min(last, i + Math.round(0.08 * fps))]
        if (Math.hypot(ahead.x - on.x, ahead.y - on.y) < STILL) {
          known[i].at.set(on.x, on.y, lift[i])
          i++
          continue
        }
        // it lands where the measure is slowest
        let land = i + Math.max(2, Math.round(0.14 * fps))
        for (let j = land; j <= i + 0.36 * fps; j++) if (flat(j - 1, j + 1) < flat(land - 1, land + 1)) land = j
        const to = seen[Math.min(last, land)]
        const high = clamp(0.02 + 0.09 * Math.hypot(to.x - on.x, to.y - on.y), 0, 0.11)
        const from = on.clone()
        for (let j = i; j < land && j <= last; j++) {
          const u = (j - i + 1) / (land - i)
          const [e, z] = [smooth(u), high * Math.sin(Math.PI * u)]
          known[j].at.set(from.x + (to.x - from.x) * e, from.y + (to.y - from.y) * e, Math.max(z, lift[j]))
        }
        on.copy(to)
        i = land
      }
    }
  }

  /** every place and direction smoothed over a few hundredths of a second */
  private calm(poses: (Pose | null)[]): (Pose | null)[] {
    const sigma = 0.03 * this.from.fps
    const r = Math.ceil(2.5 * sigma)
    return poses.map((p, i) => {
      if (!p) return null
      const out = copy(p)
      const sums = vectors(out)
      let all = 1
      for (let d = 1; d <= r; d++) {
        const [a, b] = [poses[i - d], poses[i + d]]
        // the same on both sides, or the body would come early or late
        if (!a || !b) break
        const w = Math.exp((-d * d) / (2 * sigma * sigma))
        const [va, vb] = [vectors(a), vectors(b)]
        sums.forEach((s, k) => s.addScaledVector(va[k], w).addScaledVector(vb[k], w))
        all += 2 * w
      }
      for (const s of sums) s.divideScalar(all)
      return out
    })
  }

  /** the whole body at a picture (between two of them too), null when it is not known */
  at(i: number): Frames | null {
    const i0 = clamp(Math.floor(i), 0, this.poses.length - 1)
    const [a, b] = [this.poses[i0], this.poses[Math.min(i0 + 1, this.poses.length - 1)]]
    if (!a && !b) return null
    const p = copy((a ?? b)!)
    if (a && b) {
      const to = vectors(b)
      vectors(p).forEach((x, k) => x.lerp(to[k], i - i0))
    }
    return this.frames(p, i)
  }

  private frames(p: Pose, i: number): Frames {
    const f = {} as Frames
    // x to the right, z up the back: a trunk leans, and turns around itself
    const turned = (up: Vector3, look: Vector3) => {
      const x = look.clone().cross(up).normalize()
      return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, up.clone().cross(x), up))
    }
    const back = p.trunk.clone().normalize()
    const low = turned(UP.clone().lerp(back, 0.6).normalize(), p.low)
    const high = turned(back, p.high)
    const from = (o: { p: Vector3; q: Quaternion }, a: Vector3, b: Vector3) =>
      o.p.clone().add(b.clone().sub(a).applyQuaternion(o.q))
    const hips = v(0, JOINTS.hip.y, JOINTS.hip.z)
    f.pelvis = { p: p.hips.clone().sub(hips.sub(JOINTS.pelvis).applyQuaternion(low)), q: low }
    this.settle(f, p)
    f.spine = { p: from(f.pelvis, JOINTS.pelvis, JOINTS.spine), q: low.clone().slerp(high, 0.5) }
    f.chest = { p: from(f.spine, JOINTS.spine, JOINTS.chest), q: high }
    this.head(f, p)
    for (const k of [0, 1] as const) {
      this.arm(f, p, k, i)
      const { at, way, knee } = p.feet[k]
      const foot: Foot = {
        x: at.x + (way.x * FOOT) / 2,
        y: at.y + (way.y * FOOT) / 2,
        z: at.z,
        yaw: Math.atan2(-way.x, way.y),
      }
      leg(f, k, foot, knee)
    }
    return f
  }

  /** the hips come down until both feet can be where they were seen */
  private settle(f: Frames, p: Pose) {
    let down = 0
    for (const k of [0, 1]) {
      const joint = k ? left(JOINTS.hip) : JOINTS.hip.clone()
      const hip = f.pelvis.p.clone().add(joint.sub(JOINTS.pelvis).applyQuaternion(f.pelvis.q))
      const { at } = p.feet[k]
      const far = Math.min(Math.hypot(at.x - hip.x, at.y - hip.y), LEG * 0.94)
      // the heel gives a little more
      const most = at.z + ANKLE + 0.04 + Math.sqrt(LEG * LEG - far * far)
      down = Math.max(down, hip.z - most)
    }
    f.pelvis.p.z -= Math.min(down, 0.45)
  }

  private head(f: Frames, p: Pose) {
    f.neck = {
      p: f.chest.p.clone().add(JOINTS.neck.clone().sub(JOINTS.chest).applyQuaternion(f.chest.q)),
      q: f.chest.q,
    }
    // as far as a neck can turn from the shoulders
    // what is behind is not looked for: the head stays at the side it went by
    const ahead = p.high.clone().normalize()
    const side = ahead.clone().cross(UP)
    const off = Math.atan2(-p.eyes.dot(side), Math.max(0.4, p.eyes.dot(ahead)))
    const aside = Math.atan2(-ahead.x, ahead.y) + off
    const up = clamp(Math.atan2(p.eyes.z, Math.hypot(p.eyes.x, p.eyes.y)), -0.5, 0.75)
    const look = about(UP, aside).multiply(about(v(1, 0, 0), up))
    f.neck = { p: f.neck.p, q: f.chest.q.clone().slerp(look, 0.45) }
    f.head = { p: f.neck.p.clone().add(JOINTS.head.clone().sub(JOINTS.neck).applyQuaternion(f.neck.q)), q: look }
  }

  private arm(f: Frames, p: Pose, k: 0 | 1, i: number) {
    const s = k ? 'L' : 'R'
    const chest = f.chest.q
    const side = v(k ? -1 : 1, 0, 0).applyQuaternion(chest)
    const [upper, fore] = p.arms[k].map((w) => w.clone().normalize())
    // the shoulder blade goes up with an arm that is raised
    const joint = (k ? left(JOINTS.shoulder) : JOINTS.shoulder.clone()).sub(JOINTS.chest).applyQuaternion(chest)
    const shoulder = f.chest.p.clone().add(joint)
    shoulder.addScaledVector(UP, 0.05 * Math.max(0, upper.z + 0.5))
    let elbow = shoulder.clone().addScaledVector(upper, UPPER_ARM)
    const wrist = elbow.clone().addScaledVector(fore, FOREARM)
    // the free hand on the handle, over the racket hand
    const hold = k ? this.holds[clamp(Math.round(i), 0, this.holds.length - 1)] : 0
    let gripped: Quaternion | null = null
    if (hold > 0.01) {
      const q = f.handR.q.clone().multiply(HOLD)
      const along = v(0, 0, 1).applyQuaternion(q)
      const palm = v(0, -1, 0).applyQuaternion(f.handR.q)
      gripped = frame(along, palm).multiply(HOLD_LEFT)
      const on = HELD.clone().applyQuaternion(f.handR.q).add(f.handR.p).addScaledVector(along, 0.095)
      on.sub(left(HELD).applyQuaternion(gripped))
      wrist.lerp(on, hold)
      const bent = elbow.clone().sub(middle(shoulder, wrist)).addScaledVector(UP, -0.08)
      elbow = bend(shoulder, wrist, UPPER_ARM, FOREARM, bent)
      upper.copy(elbow).sub(shoulder).normalize()
      fore.copy(wrist).sub(elbow).normalize()
      wrist.copy(elbow).addScaledVector(fore, FOREARM)
    }
    // an arm does not go through the trunk
    const inside = wrist.clone().sub(f.chest.p).applyQuaternion(chest.clone().invert())
    if (!gripped && Math.abs(inside.x) < 0.24 && Math.abs(inside.y) < 0.2 && inside.z < 0.3) {
      inside.y = 0.2
      wrist.copy(inside.applyQuaternion(chest).add(f.chest.p))
      const bent = elbow.clone().sub(middle(shoulder, wrist))
      elbow = bend(shoulder, wrist, UPPER_ARM, FOREARM, bent)
      upper.copy(elbow).sub(shoulder).normalize()
      fore.copy(wrist).sub(elbow).normalize()
    }
    // the point of the elbow: out of the bend; of a straight arm, down and back
    const hinge = upper.clone().sub(fore).addScaledVector(UP, -0.12).addScaledVector(p.high, -0.08)
    hinge.addScaledVector(side, 0.05)
    const arm = frame(upper, hinge)
    const below = frame(fore, hinge)
    const hand = k ? this.free(fore, side, p) : this.racket(fore, side, p, wrist, i)
    if (gripped) hand.slerp(gripped, hold)
    const twisted = below.clone().multiply(THUMB_UP)
    const turn = clamp(twistOf(twisted, hand), -1.6, 1.6)
    f[`arm${s}`] = { p: shoulder, q: arm }
    f[`cap${s}`] = {
      p: shoulder.clone(),
      q: capOf(REST[`arm${s}`].q, chest.clone().invert().multiply(arm)).premultiply(chest),
    }
    f[`fore${s}`] = { p: elbow, q: below }
    f[`twist${s}`] = { p: middle(elbow, wrist), q: below.clone().multiply(about(v(0, 0, 1), turn * TWIST)) }
    f[`hand${s}`] = { p: wrist, q: hand }
  }

  /** the free hand goes on from the forearm, its palm to the other arm and to the floor */
  private free(fore: Vector3, side: Vector3, p: Pose): Quaternion {
    return frame(fore.clone().addScaledVector(p.high, 0.12), side.clone().negate().addScaledVector(UP, -0.6))
  }

  /** The hand that holds the racket: the racket goes on from the forearm, its head up; about a contact it points at
   * the shuttle, as far as a wrist can, and its strings look where the shuttle goes. */
  private racket(fore: Vector3, side: Vector3, p: Pose, wrist: Vector3, i: number): Quaternion {
    const { fps, reach = 0.46 } = this.from
    if (this.hands) {
      const i0 = clamp(Math.floor(i), 0, this.hands.length - 1)
      const [a, b] = [this.hands[i0], this.hands[i0 + 1]]
      if (a || b) return (a ?? b)!.clone().slerp((b ?? a)!, clamp(i - i0, 0, 1))
    }
    const calm = fore.clone().addScaledVector(UP, 0.45).addScaledVector(p.high, 0.25).normalize()
    // held out in front with its strings upright, then brought there the shortest way: it never spins on itself
    const front = p.high.clone().normalize()
    let grip = new Quaternion().setFromUnitVectors(front, calm).multiply(frame(front, side.clone().negate()))
    for (const c of this.contacts) {
      const d = (i - c.at) / fps
      const near = d < 0 ? smooth(1 + d / 0.13) : smooth(1 - d / 0.22)
      if (near <= 0) continue
      const to = c.shuttle ? c.shuttle.clone().sub(wrist) : fore.clone()
      // a shuttle told too far from the hand is not where it was hit: the arm says better
      const trust = 1 - smooth((to.length() - reach - 0.44) / 0.6)
      const tip = fore.clone().lerp(to.normalize(), 0.75 * trust)
      if (tip.dot(fore) < 0.35) tip.addScaledVector(fore, 0.5)
      tip.normalize()
      // one side of the strings or the other: the one the hand is nearest to
      const looks = (k: 1 | -1) => frame(tip, this.facing.clone().multiplyScalar(k))
      c.face ??= grip.angleTo(looks(1)) < grip.angleTo(looks(-1)) ? 1 : -1
      grip = grip.slerp(looks(c.face), near)
    }
    return grip.multiply(HOLD.clone().invert())
  }
}

/** how tall beside the figure: the legs and the trunk where they were seen at their longest */
function sizeOf(joints: (Float32Array | null)[]): number {
  const long = joints.flatMap((j) => {
    if (!j) return []
    const at = (k: number) => v(j[k * 3], j[k * 3 + 1], j[k * 3 + 2])
    const legs = [11, 12].map((h) => at(h).distanceTo(at(h + 2)) + at(h + 2).distanceTo(at(h + 4)))
    return [Math.max(...legs) + middle(at(5), at(6)).distanceTo(middle(at(11), at(12)))]
  })
  if (!long.length) return 1
  long.sort((a, b) => a - b)
  return clamp(long[Math.floor(long.length * 0.85)] / (THIGH + SHIN + TRUNK), 0.75, 1.15)
}

/** turns smoothed by a bell of `sigma` pictures: a hand that would flip in one takes a few */
function steady(row: (Quaternion | null)[], sigma: number): (Quaternion | null)[] {
  const r = Math.ceil(2.5 * sigma)
  return row.map((q, i) => {
    if (!q) return null
    const sum = [0, 0, 0, 0]
    for (let d = -r; d <= r; d++) {
      const o = row[i + d]
      if (!o) continue
      // a turn and its opposite are the same one
      const w = Math.exp((-d * d) / (2 * sigma * sigma)) * (o.dot(q) < 0 ? -1 : 1)
      o.toArray().forEach((x, k) => (sum[k] += w * x))
    }
    return new Quaternion().fromArray(sum).normalize()
  })
}

/** a row smoothed by a bell of `sigma` pictures */
function blur(row: number[], sigma: number): number[] {
  const r = Math.ceil(2.5 * sigma)
  return row.map((_, i) => {
    let [sum, all] = [0, 0]
    for (let d = -r; d <= r; d++) {
      const x = row[clamp(i + d, 0, row.length - 1)]
      const w = Math.exp((-d * d) / (2 * sigma * sigma))
      sum += w * x
      all += w
    }
    return sum / all
  })
}
