// Badminton court model (BWF, metres) + homography helpers (mirrors backend/nitobad/court.py)
import type { Point } from './api'

export const COURT_LENGTH = 13.4
export const COURT_WIDTH = 6.1
export const NET_Y = COURT_LENGTH / 2
const SINGLES_INSET = 0.46
const SHORT_SERVICE = 1.98
const LONG_SERVICE_DOUBLES = 0.76

export const COURT_CORNERS: Point[] = [
  [0, 0],
  [COURT_WIDTH, 0],
  [COURT_WIDTH, COURT_LENGTH],
  [0, COURT_LENGTH],
]

export function courtLines(): [Point, Point][] {
  const w = COURT_WIDTH
  const l = COURT_LENGTH
  const si = SINGLES_INSET
  const ssA = NET_Y - SHORT_SERVICE
  const ssB = NET_Y + SHORT_SERVICE
  const cx = w / 2
  return [
    [
      [0, 0],
      [w, 0],
    ],
    [
      [0, l],
      [w, l],
    ],
    [
      [0, 0],
      [0, l],
    ],
    [
      [w, 0],
      [w, l],
    ],
    [
      [si, 0],
      [si, l],
    ],
    [
      [w - si, 0],
      [w - si, l],
    ],
    [
      [0, LONG_SERVICE_DOUBLES],
      [w, LONG_SERVICE_DOUBLES],
    ],
    [
      [0, l - LONG_SERVICE_DOUBLES],
      [w, l - LONG_SERVICE_DOUBLES],
    ],
    [
      [0, ssA],
      [w, ssA],
    ],
    [
      [0, ssB],
      [w, ssB],
    ],
    [
      [cx, 0],
      [cx, ssA],
    ],
    [
      [cx, ssB],
      [cx, l],
    ],
  ]
}

export type Mat3 = number[] // row-major 3x3

/** Homography mapping src[i] -> dst[i] (4 points), via an 8x8 linear solve. */
export function homography(src: Point[], dst: Point[]): Mat3 | null {
  const A: number[][] = []
  const b: number[] = []
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i]
    const [u, v] = dst[i]
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y])
    b.push(u)
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y])
    b.push(v)
  }
  const n = 8
  for (let c = 0; c < n; c++) {
    let piv = c
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r
    if (Math.abs(A[piv][c]) < 1e-12) return null
    ;[A[c], A[piv]] = [A[piv], A[c]]
    ;[b[c], b[piv]] = [b[piv], b[c]]
    for (let r = 0; r < n; r++) {
      if (r === c) continue
      const f = A[r][c] / A[c][c]
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]
      b[r] -= f * b[c]
    }
  }
  const h = b.map((v, i) => v / A[i][i])
  return [...h, 1]
}

export function apply(H: Mat3, p: Point): Point {
  const w = H[6] * p[0] + H[7] * p[1] + H[8]
  return [(H[0] * p[0] + H[1] * p[1] + H[2]) / w, (H[3] * p[0] + H[4] * p[1] + H[5]) / w]
}

// ------------------------------------------------------------ corners out of frame
// A corner the camera does not see is placed by eye in a margin around the picture: its pixel is
// then negative, or beyond the width / height, and goes to the backend as it is (the homography
// does not need the corners inside the image).

/** Room that can be shown around the picture, as a share of its size on each side: up to twice
 * the picture, for a camera close to the court that sees little of it. */
export const MARGINS = [0, 0.1, 0.25, 0.5, 1, 1.5, 2]
export const MAX_MARGIN = MARGINS[MARGINS.length - 1]

/** The smallest margin that shows every point (pixels). */
export function marginFor(points: Point[], width: number, height: number): number {
  let out = 0
  for (const [u, v] of points) out = Math.max(out, -u / width, u / width - 1, -v / height, v / height - 1)
  return MARGINS.find((m) => m >= out - 1e-9) ?? MAX_MARGIN
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
/** Pixels to 0.1 px: enough for a homography, short in the saved settings. */
export const roundPx = (v: number) => Math.round(v * 10) / 10

/** A typed or nudged corner, kept within the widest margin so it can always be seen and dragged. */
export function withinMargin([u, v]: Point, width: number, height: number): Point {
  return [
    roundPx(clamp(u, -MAX_MARGIN * width, (1 + MAX_MARGIN) * width)),
    roundPx(clamp(v, -MAX_MARGIN * height, (1 + MAX_MARGIN) * height)),
  ]
}
