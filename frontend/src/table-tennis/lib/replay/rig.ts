// The skeleton of the replay's players: where every joint is at rest, and how a limb is laid between two joints.
//
// A player is always worked out as a right-hander at end 0, in their own space (motion.ts): metres, x to their right,
// y forward (to the net), z up from the floor. The scene turns or mirrors the whole figure for the other cases.
import { Matrix4, Quaternion, Vector3 } from 'three'

export const BONES = [
  ...(['pelvis', 'spine', 'chest', 'neck', 'head'] as const),
  ...(['capR', 'armR', 'foreR', 'twistR', 'handR'] as const),
  ...(['capL', 'armL', 'foreL', 'twistL', 'handL'] as const),
  ...(['thighR', 'shinR', 'footR', 'toeR', 'thighL', 'shinL', 'footL', 'toeL'] as const),
] as const
export type Bone = (typeof BONES)[number]
export type Frames = Record<Bone, { p: Vector3; q: Quaternion }>

const v = (x: number, y: number, z: number) => new Vector3(x, y, z)

/** Where the joints are at rest, on the right side: those of the figure (scripts/player.mjs), which stands with its arms
 * half way down and its elbows a little bent. */
export const JOINTS = {
  pelvis: v(0, 0.004, 0.965),
  spine: v(0, -0.012, 1.075),
  chest: v(0, -0.02, 1.21),
  neck: v(0, 0.012, 1.5),
  head: v(0, 0.04, 1.605),
  shoulder: v(0.202, 0.02, 1.421),
  elbow: v(0.385, 0.019, 1.219),
  wrist: v(0.519, 0.208, 1.091),
  hip: v(0.1, 0.006, 0.925),
  knee: v(0.147, 0.031, 0.52),
  ankle: v(0.198, 0.019, 0.073),
}
/** where the hand points at rest (to the middle knuckle), and where its palm looks */
const FINGERS = v(0.43, 0.772, -0.465)
const PALM_LOOKS = v(-0.66, -0.12, -0.74)

export const UPPER_ARM = JOINTS.shoulder.distanceTo(JOINTS.elbow)
export const FOREARM = JOINTS.elbow.distanceTo(JOINTS.wrist)
export const THIGH = JOINTS.hip.distanceTo(JOINTS.knee)
export const SHIN = JOINTS.knee.distanceTo(JOINTS.ankle)
/** from the ankle: down to the floor (the sole under it), and forward to the ball of the foot, where it bends */
export const SOLE = 0.02
export const ANKLE = JOINTS.ankle.z + SOLE
export const FOOT = 0.14
/** from the forearm to a hand whose thumb is up: the palm looks to the other arm */
export const THUMB_UP = new Quaternion().setFromAxisAngle(v(0, 0, 1), Math.PI / 2)
/** how much of the forearm's turn its middle takes */
export const TWIST = 0.55

/** The shakehand grip, in the space of the hand (x away from the thumb, y where the palm looks, z the fingers): the
 * handle lies across the palm, so that the blade points up to the thumb's side when the wrist is straight. */
export const HOLD = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), -0.75)
/** the middle of the hand on the handle, and from there to the middle of the blade */
export const HELD = new Vector3(0.002, 0.032, 0.086)
export const REACH = 0.122
export const BLADE = new Vector3(0, 0, REACH).applyQuaternion(HOLD).add(HELD)
export const BLADE_THICK = 0.013

/** the same place on the left of the body */
export const left = (p: Vector3) => v(-p.x, p.y, p.z)

/** the turn that lays a limb along `axis`, its joint pointing to `pole` */
export function frame(axis: Vector3, pole: Vector3, out = new Quaternion()): Quaternion {
  const z = axis.clone().normalize()
  const y = pole.clone().addScaledVector(z, -pole.dot(z))
  if (y.lengthSq() < 1e-8) y.set(0, 1, 0).addScaledVector(z, -z.y)
  y.normalize()
  return out.setFromRotationMatrix(new Matrix4().makeBasis(y.clone().cross(z), y, z))
}

/** the middle joint of a limb of two bones from `a` to `c`, bent towards `pole` */
export function bend(a: Vector3, c: Vector3, upper: number, lower: number, pole: Vector3): Vector3 {
  const way = c.clone().sub(a)
  const d = Math.min(upper + lower - 1e-4, Math.max(Math.abs(upper - lower) + 1e-4, way.length()))
  way.normalize()
  const x = (upper * upper - lower * lower + d * d) / (2 * d)
  const side = pole.clone().addScaledVector(way, -pole.dot(way))
  if (side.lengthSq() < 1e-8) side.set(0, 0, -1)
  side.normalize()
  return a
    .clone()
    .addScaledVector(way, x)
    .addScaledVector(side, Math.sqrt(Math.max(0, upper * upper - x * x)))
}

/** how far `q` turns around its own length, from `from` */
export function twistOf(from: Quaternion, q: Quaternion): number {
  const d = from.clone().invert().multiply(q)
  const turn = 2 * Math.atan2(d.z, d.w)
  return Math.atan2(Math.sin(turn), Math.cos(turn))
}
const along = (angle: number) => new Quaternion().setFromAxisAngle(v(0, 0, 1), angle)

/** The top of the arm, from the arm's own turn: the skin of the shoulder follows where the arm points, but less than
 * half of how it spins. `rest`: the arm at rest; both as seen from the chest. */
export function capOf(rest: Quaternion, arm: Quaternion): Quaternion {
  const to = (q: Quaternion) => v(0, 0, 1).applyQuaternion(q)
  const swung = new Quaternion().setFromUnitVectors(to(rest), to(arm)).multiply(rest)
  return swung.multiply(along(0.4 * twistOf(swung, arm)))
}

function rest(): Frames {
  const { shoulder, elbow, wrist, hip, knee, ankle } = JOINTS
  const hinge = elbow.clone().multiplyScalar(2).sub(shoulder).sub(wrist)
  const arm = frame(elbow.clone().sub(shoulder), hinge)
  const fore = frame(wrist.clone().sub(elbow), hinge)
  const hand = frame(FINGERS, PALM_LOOKS)
  const turn = twistOf(fore.clone().multiply(THUMB_UP), hand)
  const ahead = v(0, 1, 0)
  const side = {
    cap: { p: shoulder, q: arm },
    arm: { p: shoulder, q: arm },
    fore: { p: elbow, q: fore },
    twist: { p: elbow.clone().lerp(wrist, 0.5), q: fore.clone().multiply(along(turn * TWIST)) },
    hand: { p: wrist, q: hand },
    thigh: { p: hip, q: frame(knee.clone().sub(hip), ahead) },
    shin: { p: knee, q: frame(ankle.clone().sub(knee), ahead) },
    foot: { p: ankle, q: new Quaternion() },
    toe: { p: ankle.clone().add(v(0, FOOT, 0)), q: new Quaternion() },
  }
  const out = {} as Frames
  for (const b of ['pelvis', 'spine', 'chest', 'neck', 'head'] as const)
    out[b] = { p: JOINTS[b].clone(), q: new Quaternion() }
  for (const [k, { p, q }] of Object.entries(side)) {
    out[`${k}R` as Bone] = { p: p.clone(), q: q.clone() }
    out[`${k}L` as Bone] = mirrored({ p, q })
  }
  return out
}
/** a bone of the right side seen in a mirror: the same one on the left */
export const mirrored = ({ p, q }: { p: Vector3; q: Quaternion }) => ({
  p: left(p),
  q: new Quaternion(q.x, -q.y, -q.z, q.w),
})
export const REST = rest()
