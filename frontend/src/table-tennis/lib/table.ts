// The table in metres (ITTF), as the engine has it (backend/nitomatch/sports/table_tennis/table.py): x across
// (0 = the left sideline of the player at end 0, facing the net), y along it (0 = end 0's end line), z up from the
// playing surface.
import type { Point } from './api'

export const LENGTH = 2.74
export const WIDTH = 1.525
export const HEIGHT = 0.76
export const NET_Y = LENGTH / 2
export const NET_H = 0.1525
export const POST_OUT = 0.1525
/** where a bounce is short, half-long, long: metres from the net */
export const SHORT_M = 0.5
export const HALF_LONG_M = 0.95

/** the corners in the engine's order: end 0's left and right, end 1's right and left */
export const CORNERS: Point[] = [
  [0, 0],
  [WIDTH, 0],
  [WIDTH, LENGTH],
  [0, LENGTH],
]

export function lines(): { a: Point; b: Point; net?: boolean }[] {
  return [
    { a: [0, 0], b: [WIDTH, 0] },
    { a: [WIDTH, 0], b: [WIDTH, LENGTH] },
    { a: [WIDTH, LENGTH], b: [0, LENGTH] },
    { a: [0, LENGTH], b: [0, 0] },
    { a: [WIDTH / 2, 0], b: [WIDTH / 2, LENGTH] },
    { a: [0, NET_Y], b: [WIDTH, NET_Y], net: true },
  ]
}

/** a bounce as the player whose half it is in sees it: from their left, and from the net */
export function own(x: number, y: number): { across: number; deep: number } {
  const end = y < NET_Y ? 0 : 1
  return { across: end === 0 ? x : WIDTH - x, deep: Math.abs(y - NET_Y) }
}
