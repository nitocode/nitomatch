// How each stroke of table tennis is played in competition, for a right-hander who faces +y: the body and the racket at
// the end of the backswing, at the contact and at the end of the follow-through. The kind and the side of a stroke are
// read from the video; these gestures are not: they are what a coach would show for that stroke (docs/table-tennis.md).
import { Vector3 } from 'three'
import type { Kind } from '../api'
import { JOINT_COUNT, type Joint, posture, type Posture, settle } from './body'

export type StrokeSide = 'forehand' | 'backhand'
type V = [number, number, number]

/** a moment of a stroke; places in metres from the middle of the feet (x to the right, y to the net, z from the floor) */
interface Shape {
  /** the middle of the blade, where the side that hits looks, where the blade points, the elbow */
  blade: V
  face: V
  tip: V
  elbow: V
  /** the rest of the body, in degrees and metres (body.ts), and the wrist when it is not straight */
  body: Partial<Record<Joint, number>>
}
interface Told {
  /** for a stroke that needs time: the arm let down on the legs that bend, before the backswing */
  load?: Shape
  back: Shape
  hit: Shape
  follow: Shape
  /** seconds from the end of the backswing to the contact, and from the contact to the end of the follow-through */
  lead: number
  through: number
}
export interface Gesture {
  load?: Posture
  back: Posture
  hit: Posture
  follow: Posture
  lead: number
  through: number
  /** how far the blade leans at the contact, radians: open (it looks up) above 0, closed below */
  tilt: number
  tip: Vector3
}

// ---- the free arm: it balances the other one, and points at the ball while the shoulders turn
const FREE_READY = { fwdL: 38, outL: 22, spinL: 28, elbowL: 82, pronL: 25, extL: 8, thumbL: 0 }
const FREE_AIMS = { fwdL: 62, outL: 26, spinL: 36, elbowL: 66, pronL: 45, extL: 14, thumbL: 0 }
const FREE_TUCKED = { fwdL: 12, outL: 32, spinL: 52, elbowL: 114, pronL: 20, extL: 6, thumbL: 0 }

const NOBODY: Posture = posture(Array<number>(JOINT_COUNT).fill(0), {
  ...{ hips: 0, chest: 0, lean: 30, roll: 0, sink: 0.17, side: 0 },
  ...{ fwd: 35, out: 25, spin: 10, elbow: 85, pron: 0, ext: 0, thumb: 0 },
  ...FREE_READY,
  ...{ width: 0.72, stagger: 0.12, alert: 1 },
})

const shaped = (s: Shape, side: StrokeSide): Posture => {
  const face = new Vector3(...s.face).normalize()
  if (side === 'backhand') face.negate()
  const tip = new Vector3(...s.tip)
  tip.addScaledVector(face, -tip.dot(face)).normalize()
  return settle(posture(NOBODY, s.body), {
    foot: new Vector3(),
    blade: { at: new Vector3(...s.blade), near: 0.02 },
    face: { way: face, near: 0.12 },
    tip: { way: tip, near: 0.35 },
    elbow: { at: new Vector3(...s.elbow), near: 0.07 },
  })
}

/** waiting for the ball: low, on the front of the feet, the racket ahead at the height of the net, neither forehand nor
 * backhand */
export const READY: Posture = shaped(
  {
    blade: [0.06, 0.56, 0.98],
    face: [-1, 0.25, 0.05],
    tip: [0.05, 0.9, 0.45],
    elbow: [0.29, 0.14, 0.95],
    body: { hips: -4, chest: -5, lean: 33, sink: 0.18, side: 0, stagger: 0.12 },
  },
  'forehand',
)
/** between two points */
export const AT_EASE: Posture = posture(NOBODY, {
  ...{ hips: 0, chest: 0, lean: 5, sink: 0.015, side: 0.02, roll: 0 },
  ...{ fwd: 8, out: 13, spin: 12, elbow: 38, pron: 18, ext: 0, thumb: -8 },
  ...{ fwdL: 3, outL: 12, spinL: 14, elbowL: 24, pronL: 25, extL: 0 },
  ...{ width: 0.3, stagger: 0.04, alert: 0 },
})

/** about to serve, before the ball is tossed: the racket beside the open hand */
export const SERVE_WAIT: Record<StrokeSide, Posture> = {
  forehand: shaped(
    {
      blade: [0.42, 0.28, 1.06],
      face: [-0.55, 0.6, 0.55],
      tip: [0.1, 0.85, 0.1],
      elbow: [0.4, -0.05, 1.02],
      body: {
        ...FREE_READY,
        hips: -46,
        chest: -58,
        lean: 30,
        sink: 0.12,
        side: 0.04,
        width: 0.5,
        stagger: 0.24,
        alert: 0,
      },
    },
    'forehand',
  ),
  backhand: shaped(
    {
      blade: [0.02, 0.4, 1.08],
      face: [0.1, 0.7, 0.7],
      tip: [-0.8, 0.4, 0.1],
      elbow: [0.29, 0.2, 1.0],
      body: { ...FREE_READY, hips: 6, chest: 8, lean: 30, sink: 0.12, width: 0.54, stagger: -0.04, alert: 0 },
    },
    'backhand',
  ),
}

const FORE_BACK = { ...FREE_AIMS, stagger: 0.26 }
const FORE_HIT = { ...FREE_READY, outL: 32, stagger: 0.24 }
const FORE_DONE = { ...FREE_TUCKED, stagger: 0.16 }
const BACK_ALL = { ...FREE_READY, outL: 32, spinL: 46, elbowL: 100, stagger: 0.03 }

const FORE: Record<Exclude<Kind, 'stroke'>, Told> = {
  // from below and behind, the whole body turning from the right leg to the left one, up to the forehead
  topspin: {
    load: {
      blade: [0.5, 0.08, 0.56],
      face: [0.1, 0.95, -0.25],
      tip: [0.25, 0.1, -0.95],
      elbow: [0.4, -0.02, 0.86],
      body: { ...FORE_BACK, hips: -34, chest: -48, lean: 36, roll: 8, sink: 0.27, side: 0.1 },
    },
    back: {
      blade: [0.68, -0.26, 0.64],
      face: [0.45, 0.65, -0.6],
      tip: [0.65, -0.45, -0.6],
      elbow: [0.43, -0.12, 0.88],
      body: { ...FORE_BACK, hips: -48, chest: -70, lean: 34, roll: 10, sink: 0.29, side: 0.13, ext: 12 },
    },
    hit: {
      blade: [0.56, 0.42, 1.02],
      face: [-0.1, 0.84, -0.52],
      tip: [0.92, 0.3, 0.1],
      elbow: [0.36, 0.13, 0.98],
      body: { ...FORE_HIT, hips: -10, chest: -16, lean: 27, roll: 2, sink: 0.17, side: 0.0 },
    },
    follow: {
      blade: [-0.04, 0.56, 1.5],
      face: [-0.75, 0.3, -0.55],
      tip: [-0.35, 0.65, 0.65],
      elbow: [0.24, 0.35, 1.2],
      body: { ...FORE_DONE, hips: 22, chest: 32, lean: 15, roll: -5, sink: 0.1, side: -0.13 },
    },
    lead: 0.17,
    through: 0.17,
  },
  drive: {
    back: {
      blade: [0.62, 0.0, 0.93],
      face: [0.45, 0.85, -0.25],
      tip: [0.9, -0.3, -0.1],
      elbow: [0.38, -0.05, 0.98],
      body: { ...FORE_BACK, hips: -30, chest: -46, lean: 28, roll: 5, sink: 0.2, side: 0.08, ext: 10 },
    },
    hit: {
      blade: [0.52, 0.48, 1.0],
      face: [-0.05, 0.96, -0.24],
      tip: [0.92, 0.3, 0.2],
      elbow: [0.35, 0.16, 0.98],
      body: { ...FORE_HIT, hips: -8, chest: -14, lean: 27, sink: 0.17, side: 0.01 },
    },
    follow: {
      blade: [0.04, 0.64, 1.3],
      face: [-0.7, 0.6, -0.35],
      tip: [0.1, 0.65, 0.7],
      elbow: [0.27, 0.3, 1.08],
      body: { ...FORE_DONE, hips: 12, chest: 18, lean: 25, roll: -3, sink: 0.15, side: -0.07 },
    },
    lead: 0.15,
    through: 0.15,
  },
  // above the shoulder, then through the ball and down
  smash: {
    back: {
      blade: [0.6, -0.12, 1.36],
      face: [0.55, 0.8, -0.15],
      tip: [0.45, -0.4, 0.8],
      elbow: [0.47, -0.08, 1.12],
      body: { ...FORE_BACK, hips: -45, chest: -65, lean: 16, roll: 5, sink: 0.11, side: 0.12, ext: 14 },
    },
    hit: {
      blade: [0.46, 0.5, 1.28],
      face: [-0.05, 0.93, -0.36],
      tip: [0.75, 0.2, 0.6],
      elbow: [0.38, 0.17, 1.12],
      body: { ...FORE_HIT, hips: -4, chest: -8, lean: 20, sink: 0.09, side: -0.02 },
    },
    follow: {
      blade: [-0.26, 0.5, 1.02],
      face: [-0.75, 0.1, -0.65],
      tip: [-0.7, 0.6, 0.0],
      elbow: [0.17, 0.32, 1.06],
      body: { ...FORE_DONE, hips: 26, chest: 42, lean: 32, roll: -5, sink: 0.14, side: -0.14 },
    },
    lead: 0.16,
    through: 0.15,
  },
  // under the ball and forward, short, from the elbow
  push: {
    back: {
      blade: [0.38, 0.32, 1.07],
      face: [0.1, 0.72, 0.68],
      tip: [0.75, 0.5, 0.25],
      elbow: [0.35, 0.05, 0.99],
      body: { ...FORE_HIT, hips: -14, chest: -24, lean: 34, sink: 0.18, side: 0.03, ext: 12 },
    },
    hit: {
      blade: [0.34, 0.62, 0.95],
      face: [0.0, 0.76, 0.64],
      tip: [0.75, 0.62, 0.0],
      elbow: [0.32, 0.22, 0.98],
      body: { ...FORE_HIT, hips: -8, chest: -14, lean: 39, sink: 0.19, side: 0.0 },
    },
    follow: {
      blade: [0.27, 0.77, 0.91],
      face: [-0.1, 0.66, 0.74],
      tip: [0.55, 0.8, 0.0],
      elbow: [0.3, 0.34, 0.98],
      body: { ...FORE_HIT, hips: -2, chest: -5, lean: 42, sink: 0.19, side: -0.02 },
    },
    lead: 0.17,
    through: 0.15,
  },
  // from the ear down to the knee
  chop: {
    back: {
      blade: [0.54, 0.0, 1.38],
      face: [0.35, 0.75, 0.55],
      tip: [0.5, -0.1, 0.85],
      elbow: [0.43, -0.02, 1.1],
      body: { ...FORE_BACK, hips: -32, chest: -50, lean: 20, roll: 4, sink: 0.13, side: 0.1 },
    },
    hit: {
      blade: [0.52, 0.42, 0.92],
      face: [0.05, 0.8, 0.6],
      tip: [0.88, 0.4, -0.15],
      elbow: [0.39, 0.12, 0.98],
      body: { ...FORE_HIT, hips: -14, chest: -22, lean: 31, sink: 0.22, side: 0.02 },
    },
    follow: {
      blade: [0.26, 0.72, 0.74],
      face: [-0.15, 0.55, 0.8],
      tip: [0.45, 0.85, -0.2],
      elbow: [0.3, 0.33, 0.92],
      body: { ...FORE_HIT, hips: 0, chest: 2, lean: 40, sink: 0.25, side: -0.06 },
    },
    lead: 0.18,
    through: 0.17,
  },
  // the racket put in the ball's way, closed; the ball does the rest
  block: {
    back: {
      blade: [0.44, 0.43, 1.02],
      face: [0.0, 0.94, -0.3],
      tip: [0.85, 0.35, 0.35],
      elbow: [0.35, 0.09, 0.98],
      body: { ...FORE_HIT, hips: -12, chest: -18, lean: 30, sink: 0.17, side: 0.03 },
    },
    hit: {
      blade: [0.42, 0.52, 1.02],
      face: [-0.03, 0.92, -0.36],
      tip: [0.85, 0.35, 0.35],
      elbow: [0.34, 0.16, 0.98],
      body: { ...FORE_HIT, hips: -10, chest: -14, lean: 31, sink: 0.17, side: 0.01 },
    },
    follow: {
      blade: [0.38, 0.6, 1.03],
      face: [-0.08, 0.88, -0.45],
      tip: [0.82, 0.4, 0.35],
      elbow: [0.33, 0.22, 0.99],
      body: { ...FORE_HIT, hips: -8, chest: -11, lean: 32, sink: 0.17, side: 0.0 },
    },
    lead: 0.13,
    through: 0.12,
  },
  // over the table, the right foot under it, the forearm and the wrist alone
  flick: {
    back: {
      blade: [0.37, 0.56, 0.96],
      face: [0.35, 0.92, 0.1],
      tip: [0.75, 0.55, -0.1],
      elbow: [0.33, 0.23, 1.02],
      body: { ...FORE_HIT, hips: -8, chest: -18, lean: 40, sink: 0.18, side: 0.03, stagger: -0.16, ext: 26 },
    },
    hit: {
      blade: [0.32, 0.7, 1.0],
      face: [-0.05, 0.97, -0.12],
      tip: [0.7, 0.6, 0.1],
      elbow: [0.32, 0.31, 1.03],
      body: { ...FORE_HIT, hips: -4, chest: -10, lean: 42, sink: 0.18, side: 0.01, stagger: -0.2, ext: 5 },
    },
    follow: {
      blade: [0.12, 0.76, 1.15],
      face: [-0.7, 0.55, -0.4],
      tip: [0.2, 0.8, 0.5],
      elbow: [0.3, 0.38, 1.08],
      body: { ...FORE_HIT, hips: 0, chest: 0, lean: 41, sink: 0.17, side: -0.02, stagger: -0.2, ext: -14 },
    },
    lead: 0.13,
    through: 0.13,
  },
  // far from the table, lifted from the knee to above the head
  lob: {
    back: {
      blade: [0.62, -0.08, 0.66],
      face: [0.4, 0.75, 0.4],
      tip: [0.7, -0.2, -0.65],
      elbow: [0.42, -0.02, 0.88],
      body: { ...FORE_BACK, hips: -38, chest: -52, lean: 30, roll: 8, sink: 0.29, side: 0.1 },
    },
    hit: {
      blade: [0.55, 0.42, 0.92],
      face: [0.0, 0.86, 0.5],
      tip: [0.9, 0.35, -0.1],
      elbow: [0.38, 0.14, 0.97],
      body: { ...FORE_HIT, hips: -12, chest: -18, lean: 24, sink: 0.18, side: 0.0 },
    },
    follow: {
      blade: [0.08, 0.5, 1.66],
      face: [-0.6, 0.5, 0.2],
      tip: [-0.1, 0.3, 0.9],
      elbow: [0.29, 0.34, 1.3],
      body: { ...FORE_DONE, hips: 12, chest: 18, lean: 10, sink: 0.06, side: -0.08 },
    },
    lead: 0.19,
    through: 0.19,
  },
  // the pendulum: side on, the elbow high, the forearm swings under it like a clock's
  serve: {
    back: {
      blade: [0.6, 0.02, 1.27],
      face: [0.1, 0.75, 0.6],
      tip: [0.75, -0.35, 0.45],
      elbow: [0.42, 0.0, 1.2],
      body: {
        ...FREE_READY,
        hips: -52,
        chest: -72,
        lean: 27,
        sink: 0.12,
        side: 0.08,
        ext: 20,
        width: 0.5,
        stagger: 0.24,
        outL: 40,
      },
    },
    hit: {
      blade: [0.34, 0.33, 0.96],
      face: [-0.35, 0.82, 0.42],
      tip: [0.3, 0.5, -0.75],
      elbow: [0.4, 0.13, 1.18],
      body: {
        ...FREE_TUCKED,
        hips: -38,
        chest: -52,
        lean: 40,
        sink: 0.21,
        side: 0.0,
        width: 0.5,
        stagger: 0.24,
        outL: 44,
      },
    },
    follow: {
      blade: [-0.02, 0.4, 0.93],
      face: [-0.9, 0.2, 0.3],
      tip: [-0.35, 0.6, -0.65],
      elbow: [0.35, 0.22, 1.12],
      body: {
        ...FREE_TUCKED,
        hips: -16,
        chest: -22,
        lean: 43,
        sink: 0.23,
        side: -0.07,
        width: 0.54,
        stagger: 0.22,
        ext: -14,
      },
    },
    lead: 0.15,
    through: 0.14,
  },
}

const BACK: Record<Exclude<Kind, 'stroke'>, Told> = {
  // from between the thighs, the wrist wound towards the belly, the elbow ahead; the forearm opens like a fan
  topspin: {
    back: {
      blade: [-0.1, 0.34, 0.62],
      face: [-0.35, 0.5, -0.75],
      tip: [-0.65, -0.1, -0.7],
      elbow: [0.27, 0.27, 0.86],
      body: { ...BACK_ALL, hips: 12, chest: 18, lean: 43, sink: 0.31, side: -0.05, ext: -32 },
    },
    hit: {
      blade: [-0.03, 0.6, 1.0],
      face: [0.0, 0.84, -0.53],
      tip: [-0.92, 0.25, 0.2],
      elbow: [0.31, 0.32, 1.02],
      body: { ...BACK_ALL, hips: 3, chest: 4, lean: 32, sink: 0.18, side: 0.0, ext: -4 },
    },
    follow: {
      blade: [0.36, 0.82, 1.34],
      face: [0.45, 0.45, -0.75],
      tip: [0.2, 0.8, 0.55],
      elbow: [0.35, 0.42, 1.17],
      body: { ...BACK_ALL, hips: -8, chest: -14, lean: 17, sink: 0.1, side: 0.05, ext: 16 },
    },
    lead: 0.16,
    through: 0.17,
  },
  drive: {
    back: {
      blade: [-0.08, 0.36, 0.95],
      face: [-0.2, 0.92, -0.25],
      tip: [-0.9, -0.1, 0.15],
      elbow: [0.29, 0.22, 0.96],
      body: { ...BACK_ALL, hips: 7, chest: 10, lean: 34, sink: 0.19, side: -0.03, ext: -16 },
    },
    hit: {
      blade: [-0.02, 0.6, 1.02],
      face: [0.0, 0.96, -0.26],
      tip: [-0.85, 0.3, 0.42],
      elbow: [0.31, 0.3, 1.0],
      body: { ...BACK_ALL, hips: 2, chest: 2, lean: 32, sink: 0.17, side: 0.0 },
    },
    follow: {
      blade: [0.2, 0.76, 1.18],
      face: [0.3, 0.85, -0.45],
      tip: [-0.35, 0.6, 0.72],
      elbow: [0.33, 0.37, 1.06],
      body: { ...BACK_ALL, hips: -4, chest: -7, lean: 30, sink: 0.15, side: 0.03, ext: 10 },
    },
    lead: 0.15,
    through: 0.15,
  },
  smash: {
    back: {
      blade: [-0.12, 0.38, 1.2],
      face: [-0.3, 0.9, -0.2],
      tip: [-0.85, -0.1, 0.4],
      elbow: [0.29, 0.25, 1.1],
      body: { ...BACK_ALL, hips: 14, chest: 24, lean: 24, sink: 0.13, side: -0.06, ext: -20 },
    },
    hit: {
      blade: [0.0, 0.62, 1.2],
      face: [0.0, 0.92, -0.38],
      tip: [-0.7, 0.3, 0.62],
      elbow: [0.32, 0.31, 1.1],
      body: { ...BACK_ALL, hips: 2, chest: 3, lean: 25, sink: 0.11, side: 0.0 },
    },
    follow: {
      blade: [0.4, 0.74, 1.08],
      face: [0.55, 0.55, -0.6],
      tip: [0.2, 0.9, 0.2],
      elbow: [0.35, 0.33, 1.08],
      body: { ...BACK_ALL, hips: -10, chest: -18, lean: 32, sink: 0.14, side: 0.05, ext: 12 },
    },
    lead: 0.15,
    through: 0.15,
  },
  // from the chest, open, under the ball and forward: the forearm unfolds from the elbow
  push: {
    back: {
      blade: [0.0, 0.37, 1.07],
      face: [-0.1, 0.74, 0.66],
      tip: [-0.85, 0.25, 0.3],
      elbow: [0.3, 0.18, 0.98],
      body: { ...BACK_ALL, hips: 5, chest: 7, lean: 35, sink: 0.18, side: -0.02, ext: -10 },
    },
    hit: {
      blade: [0.0, 0.62, 0.96],
      face: [0.0, 0.76, 0.64],
      tip: [-0.82, 0.5, 0.0],
      elbow: [0.31, 0.29, 0.98],
      body: { ...BACK_ALL, hips: 2, chest: 2, lean: 38, sink: 0.19, side: 0.0, ext: 0 },
    },
    follow: {
      blade: [0.04, 0.78, 0.91],
      face: [0.08, 0.66, 0.74],
      tip: [-0.68, 0.7, -0.05],
      elbow: [0.31, 0.38, 0.98],
      body: { ...BACK_ALL, hips: 0, chest: -2, lean: 41, sink: 0.19, side: 0.01, ext: 8 },
    },
    lead: 0.17,
    through: 0.15,
  },
  chop: {
    back: {
      blade: [-0.12, 0.33, 1.32],
      face: [-0.3, 0.75, 0.58],
      tip: [-0.7, 0.0, 0.7],
      elbow: [0.28, 0.24, 1.1],
      body: { ...BACK_ALL, hips: 20, chest: 34, lean: 22, sink: 0.13, side: -0.08, stagger: -0.12 },
    },
    hit: {
      blade: [-0.06, 0.56, 0.92],
      face: [-0.05, 0.8, 0.6],
      tip: [-0.88, 0.42, -0.1],
      elbow: [0.29, 0.29, 0.99],
      body: { ...BACK_ALL, hips: 10, chest: 16, lean: 34, sink: 0.21, side: -0.02, stagger: -0.12 },
    },
    follow: {
      blade: [0.2, 0.76, 0.76],
      face: [0.15, 0.55, 0.82],
      tip: [-0.5, 0.82, -0.2],
      elbow: [0.32, 0.36, 0.95],
      body: { ...BACK_ALL, hips: 0, chest: 0, lean: 41, sink: 0.25, side: 0.03, stagger: -0.12, ext: 10 },
    },
    lead: 0.18,
    through: 0.17,
  },
  block: {
    back: {
      blade: [0.0, 0.48, 1.02],
      face: [0.0, 0.95, -0.28],
      tip: [-0.88, 0.2, 0.42],
      elbow: [0.3, 0.24, 0.98],
      body: { ...BACK_ALL, hips: 3, chest: 4, lean: 33, sink: 0.17, side: -0.01 },
    },
    hit: {
      blade: [0.0, 0.57, 1.02],
      face: [0.0, 0.93, -0.35],
      tip: [-0.88, 0.25, 0.42],
      elbow: [0.31, 0.29, 0.99],
      body: { ...BACK_ALL, hips: 2, chest: 2, lean: 33, sink: 0.17, side: 0.0 },
    },
    follow: {
      blade: [0.03, 0.65, 1.03],
      face: [0.04, 0.88, -0.45],
      tip: [-0.82, 0.35, 0.42],
      elbow: [0.31, 0.33, 1.0],
      body: { ...BACK_ALL, hips: 1, chest: 0, lean: 33, sink: 0.17, side: 0.01 },
    },
    lead: 0.13,
    through: 0.12,
  },
  // the "banana": the elbow high and ahead over the table, the blade hanging, the wrist unwinds around the ball
  flick: {
    back: {
      blade: [0.02, 0.52, 0.96],
      face: [-0.45, 0.8, -0.35],
      tip: [-0.75, -0.25, -0.45],
      elbow: [0.32, 0.4, 1.13],
      body: { ...BACK_ALL, hips: 5, chest: 9, lean: 42, sink: 0.18, side: 0.0, stagger: -0.16, ext: -36 },
    },
    hit: {
      blade: [0.02, 0.7, 1.0],
      face: [0.0, 0.92, -0.38],
      tip: [-0.88, 0.35, -0.1],
      elbow: [0.33, 0.43, 1.13],
      body: { ...BACK_ALL, hips: 2, chest: 2, lean: 42, sink: 0.18, side: 0.01, stagger: -0.18, ext: -8 },
    },
    follow: {
      blade: [0.36, 0.84, 1.17],
      face: [0.55, 0.65, -0.5],
      tip: [-0.05, 0.85, 0.5],
      elbow: [0.35, 0.43, 1.13],
      body: { ...BACK_ALL, hips: -4, chest: -6, lean: 38, sink: 0.16, side: 0.03, stagger: -0.18, ext: 18 },
    },
    lead: 0.13,
    through: 0.13,
  },
  lob: {
    back: {
      blade: [-0.12, 0.36, 0.7],
      face: [-0.2, 0.8, 0.4],
      tip: [-0.7, 0.1, -0.6],
      elbow: [0.27, 0.23, 0.9],
      body: { ...BACK_ALL, hips: 16, chest: 26, lean: 36, sink: 0.28, side: -0.05, ext: -10 },
    },
    hit: {
      blade: [-0.03, 0.58, 0.94],
      face: [0.0, 0.86, 0.5],
      tip: [-0.9, 0.3, 0.0],
      elbow: [0.3, 0.3, 0.99],
      body: { ...BACK_ALL, hips: 6, chest: 8, lean: 28, sink: 0.18, side: 0.0 },
    },
    follow: {
      blade: [0.3, 0.6, 1.55],
      face: [0.4, 0.75, 0.35],
      tip: [0.05, 0.1, 0.95],
      elbow: [0.35, 0.37, 1.24],
      body: { ...BACK_ALL, hips: -6, chest: -10, lean: 12, sink: 0.07, side: 0.04, ext: 8 },
    },
    lead: 0.19,
    through: 0.19,
  },
  // from the left hip, across and forward
  serve: {
    back: {
      blade: [-0.2, 0.3, 1.1],
      face: [-0.1, 0.75, 0.6],
      tip: [-0.85, -0.05, 0.3],
      elbow: [0.24, 0.27, 1.05],
      body: {
        ...FREE_TUCKED,
        hips: 16,
        chest: 24,
        lean: 30,
        sink: 0.14,
        side: -0.04,
        width: 0.54,
        stagger: -0.04,
        ext: -22,
      },
    },
    hit: {
      blade: [0.0, 0.52, 0.96],
      face: [0.1, 0.86, 0.45],
      tip: [-0.88, 0.4, -0.15],
      elbow: [0.29, 0.3, 1.06],
      body: { ...FREE_TUCKED, hips: 6, chest: 8, lean: 34, sink: 0.17, side: 0.0, width: 0.54, stagger: -0.04 },
    },
    follow: {
      blade: [0.38, 0.66, 1.02],
      face: [0.6, 0.65, 0.3],
      tip: [-0.1, 0.95, 0.1],
      elbow: [0.35, 0.32, 1.05],
      body: {
        ...FREE_TUCKED,
        hips: -6,
        chest: -12,
        lean: 34,
        sink: 0.17,
        side: 0.04,
        width: 0.54,
        stagger: -0.04,
        ext: 16,
      },
    },
    lead: 0.15,
    through: 0.14,
  },
}

const known = new Map<string, Gesture>()
/** the model gesture of a stroke; one whose kind was not read is played as a drive, the plainest of them */
export function gesture(kind: Kind, side: StrokeSide): Gesture {
  const key = `${kind} ${side}`
  const seen = known.get(key)
  if (seen) return seen
  const told = (side === 'forehand' ? FORE : BACK)[kind === 'stroke' ? 'drive' : kind]
  const { load, back, hit, follow, lead, through } = told
  const g: Gesture = {
    load: load && shaped(load, side),
    back: shaped(back, side),
    hit: shaped(hit, side),
    follow: shaped(follow, side),
    lead,
    through,
    tilt: Math.asin(hit.face[2] / Math.hypot(...hit.face)),
    tip: new Vector3(...hit.tip),
  }
  known.set(key, g)
  return g
}
