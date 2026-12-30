// Where the replay is seen from: the place of the camera for every view, how it follows the ball, and the way from one
// view to the next, around the table and never through a player.
import { LENGTH, NET_Y, WIDTH } from '../table'
import type { V3 } from '../play'
import { mix, smooth } from './keys'

export type View = 'tv' | 'video' | 'end0' | 'end1' | 'side' | 'top'
export const VIEWS: View[] = ['tv', 'video', 'end0', 'end1', 'side', 'top']
/** the angle of view, degrees, of a picture at least WIDE times as wide as it is high */
export const FOV = 34
const WIDE = 1.6

export interface Seen {
  eye: V3
  to: V3
}
const MID = WIDTH / 2

/** the video's camera may stand far away with a long lens: same direction, from where both players fill the view */
function near([x, y, z]: V3): V3 {
  const [dx, dy, dz] = [x - MID, y - NET_Y, Math.max(0.5, z)]
  const k = Math.min(8.2, Math.max(6.4, Math.hypot(dx, dy, dz))) / Math.max(0.1, Math.hypot(dx, dy, dz))
  return [MID + dx * k, NET_Y + dy * k, Math.max(0.75, dz * k)]
}

/** a view of the rally with the ball at `ball`; `eye`: where the video's camera was */
export function seen(v: View, ball: V3, eye: V3 | null): Seen {
  const [bx, by] = [ball[0] - MID, ball[1] - NET_Y]
  // the side the video was filmed from, so that the replay reads like the video
  const s = (eye?.[0] ?? 1) < MID ? -1 : 1
  switch (v) {
    case 'tv':
      return {
        eye: [MID + s * 4.2 + bx * 0.25, NET_Y - 5.1 + by * 0.12, 2.15],
        to: [MID + bx * 0.2, NET_Y + by * 0.14, 0.16],
      }
    case 'video':
      return { eye: near(eye ?? [MID + 3.4, -4, 1.4]), to: [MID, NET_Y, 0] }
    case 'end0':
      return { eye: [MID + 1.5 + bx * 0.3, -4.3, 2.3], to: [MID + bx * 0.25, NET_Y + 0.2, 0.02] }
    case 'end1':
      return { eye: [MID - 1.5 + bx * 0.3, LENGTH + 4.3, 2.3], to: [MID + bx * 0.25, NET_Y - 0.2, 0.02] }
    case 'side':
      return { eye: [MID + s * 6.6, NET_Y + by * 0.18, 0.75], to: [MID, NET_Y + by * 0.18, 0.2] }
    case 'top':
      return { eye: [MID + s * 0.02, NET_Y, 7], to: [MID, NET_Y, 0] }
  }
}

/** a picture narrower than usual (a phone): the camera's angle opens so that both players stay in it */
export function angleFor(aspect: number): number {
  const half = Math.tan((FOV * Math.PI) / 360) * Math.max(1, WIDE / aspect)
  return (Math.atan(half) * 360) / Math.PI
}

/** the camera `u` of the way (0 to 1) between two places, turning around what it looks at */
export function between(a: Seen, b: Seen, u: number): Seen {
  const e = smooth(u)
  const to = a.to.map((x, i) => mix(x, b.to[i], e)) as V3
  const polar = ({ eye, to }: Seen) => {
    const [x, y, z] = eye.map((c, i) => c - to[i])
    return { r: Math.hypot(x, y, z), up: Math.atan2(z, Math.hypot(x, y)), way: Math.atan2(y, x) }
  }
  const [p, q] = [polar(a), polar(b)]
  // seen from right above, the way round means nothing: it takes that of the other view
  const turn = Math.atan2(Math.sin(q.way - p.way), Math.cos(q.way - p.way))
  const [r, up, way] = [mix(p.r, q.r, e), mix(p.up, q.up, e), p.way + turn * e]
  return {
    eye: [to[0] + r * Math.cos(up) * Math.cos(way), to[1] + r * Math.cos(up) * Math.sin(way), to[2] + r * Math.sin(up)],
    to,
  }
}
