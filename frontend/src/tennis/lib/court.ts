// The court in metres, tennis (ITF) or padel (FIP): x across (0 = the left side seen from end A), y along (0 = end A's
// back line, the camera's end), as the engine (backend/nitomatch/sports/tennis/court.py) has it.
import type { Point } from './api'

export function court(padel: boolean) {
  const LENGTH = padel ? 20 : 23.77
  const WIDTH = padel ? 10 : 10.97
  const ALLEY = padel ? 0 : 1.37
  const NET_Y = LENGTH / 2
  const SERVICE_FROM_NET = padel ? 6.95 : 6.4

  /** the corners clicked, in order: end A (near) left, end A right, end B right, end B left */
  const CORNERS: Point[] = padel
    ? [
        [0, 3.05],
        [WIDTH, 3.05],
        [WIDTH, 16.95],
        [0, 16.95],
      ]
    : [
        [0, 0],
        [WIDTH, 0],
        [WIDTH, LENGTH],
        [0, LENGTH],
      ]

  /** the painted lines (and the net) of a court */
  function lines(): { a: Point; b: Point; net?: boolean }[] {
    const s1 = NET_Y - SERVICE_FROM_NET
    const s2 = NET_Y + SERVICE_FROM_NET
    const segments: { a: Point; b: Point; net?: boolean }[] = [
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
    if (!padel) return segments
    return [
      ...segments.slice(0, 4),
      ...segments.slice(6, 9),
      { a: [0, NET_Y] as Point, b: [WIDTH, NET_Y] as Point, net: true },
    ]
  }

  return { LENGTH, WIDTH, ALLEY, NET_Y, SERVICE_FROM_NET, CORNERS, lines }
}
