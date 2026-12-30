// The tennis court in metres (ITF): x across (0 = the left doubles sideline seen from end A), y along (0 = end A's
// baseline, the camera's end), as the engine (backend/nitomatch/sports/tennis/court.py) has it.
import type { Point } from './api'

export const LENGTH = 23.77
export const WIDTH = 10.97
export const ALLEY = 1.37
export const NET_Y = LENGTH / 2
export const SERVICE_FROM_NET = 6.4

/** the corners clicked, in order: end A (near) left, end A right, end B right, end B left */
export const CORNERS: Point[] = [
  [0, 0],
  [WIDTH, 0],
  [WIDTH, LENGTH],
  [0, LENGTH],
]

/** the painted lines (and the net) of a court */
export function lines(): { a: Point; b: Point; net?: boolean }[] {
  const s1 = NET_Y - SERVICE_FROM_NET
  const s2 = NET_Y + SERVICE_FROM_NET
  return [
    { a: [0, 0], b: [WIDTH, 0] },
    { a: [0, LENGTH], b: [WIDTH, LENGTH] },
    { a: [0, 0], b: [0, LENGTH] },
    { a: [WIDTH, 0], b: [WIDTH, LENGTH] },
    { a: [ALLEY, 0], b: [ALLEY, LENGTH] },
    { a: [WIDTH - ALLEY, 0], b: [WIDTH - ALLEY, LENGTH] },
    { a: [ALLEY, s1], b: [WIDTH - ALLEY, s1] },
    { a: [ALLEY, s2], b: [WIDTH - ALLEY, s2] },
    { a: [WIDTH / 2, s1], b: [WIDTH / 2, s2] },
    { a: [WIDTH / 2, 0], b: [WIDTH / 2, 0.15] },
    { a: [WIDTH / 2, LENGTH - 0.15], b: [WIDTH / 2, LENGTH] },
    { a: [-0.914, NET_Y], b: [WIDTH + 0.914, NET_Y], net: true },
  ]
}
