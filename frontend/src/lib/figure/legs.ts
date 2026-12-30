// The legs of a player: a foot on the floor, the ankle above it, the knee between it and the hip.
import { Quaternion, Vector3 } from 'three'
import { ANKLE, bend, FOOT, frame, type Frames, JOINTS, left, SHIN, THIGH } from './rig'

/** the middle of a foot on the floor, how high it is lifted, and where it points (0: ahead, +y) */
export interface Foot {
  x: number
  y: number
  z: number
  yaw: number
}

const v = (x: number, y: number, z: number) => new Vector3(x, y, z)
const UP = v(0, 0, 1)
/** hip to ankle, the knee never quite straight */
export const LEG = (THIGH + SHIN) * 0.985
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))

/** The leg of a side (0: right, 1: left) from the pelvis, already in `f`, to a foot. `bent`: the way the knee points,
 * ahead of the foot when it is not known. */
export function leg(f: Frames, k: 0 | 1, foot: Foot, bent?: Vector3) {
  const s = k ? 'L' : 'R'
  const on = (p: Vector3) => (k ? left(p) : p)
  const hip = f.pelvis.p.clone().add(on(JOINTS.hip).clone().sub(JOINTS.pelvis).applyQuaternion(f.pelvis.q))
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
  const pole = bent ?? v((k ? -1 : 1) * 0.32, 1, 0).applyAxisAngle(UP, foot.yaw)
  const knee = bend(hip, ankle, THIGH, SHIN, pole)
  f[`thigh${s}`] = { p: hip, q: frame(knee.clone().sub(hip), pole) }
  f[`shin${s}`] = { p: knee, q: frame(ankle.clone().sub(knee), pole) }
  f[`foot${s}`] = { p: ankle, q: at.q }
  // the toes stay flat on the floor under a heel that rises
  f[`toe${s}`] = { p: toe.setZ(foot.z + ANKLE), q: flat }
}
