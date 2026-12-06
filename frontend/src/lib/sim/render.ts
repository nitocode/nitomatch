/**
 * Draws the fake "video" of a synthetic match (lib/sim/match.ts): a sports hall, the
 * court, the net, four stylised players with a real skeleton (COCO 17 keypoints, like
 * YOLO-pose) and the shuttle, seen by a fixed camera. Everything is computed in metres
 * and projected with a pinhole camera, so the HUD can use the same projection.
 */
import {
  COURT,
  playerPos,
  rallyAt,
  sampleAt,
  shuttleAt,
  type Match,
  type Shot,
  type ShuttleState,
  type V2,
  type V3,
} from './match'

export const VW = 1280
export const VH = 720

// ------------------------------------------------------------------ camera
export type CameraKey = 'broadcast' | 'corner' | 'side'
interface CameraDef {
  pos: V3
  target: V3
  fov: number
}
export const CAMERAS: Record<CameraKey, CameraDef> = {
  broadcast: { pos: [-6.4, 3.05, 6.2], target: [7.6, 3.05, 0], fov: 44 },
  corner: { pos: [-4.5, -6.5, 6.2], target: [6.9, 3.2, 0.3], fov: 44 },
  side: { pos: [6.1, -8.6, 5.2], target: [6.7, 3.05, 0.2], fov: 58 },
}

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1
  return [a[0] / l, a[1] / l, a[2] / l]
}
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k]
const lerp3 = (a: V3, b: V3, t: number): V3 => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
]
const smooth = (u: number) => {
  const v = Math.min(1, Math.max(0, u))
  return v * v * (3 - 2 * v)
}

export class View {
  readonly pos: V3
  readonly f: number
  private R: V3
  private U: V3
  private F: V3
  constructor(public readonly key: CameraKey) {
    const c = CAMERAS[key]
    this.pos = c.pos
    this.F = norm(sub(c.target, c.pos))
    this.R = norm(cross(this.F, [0, 0, 1]))
    this.U = cross(this.R, this.F)
    this.f = VH / 2 / Math.tan(((c.fov / 2) * Math.PI) / 180)
  }
  /** camera coordinates: x right, y up, z forward (depth) */
  cam(p: V3): V3 {
    const d = sub(p, this.pos)
    return [dot(d, this.R), dot(d, this.U), dot(d, this.F)]
  }
  /** pixel [u, v] and depth; null behind the camera */
  project(p: V3): [number, number, number] | null {
    const c = this.cam(p)
    if (c[2] < 0.15) return null
    return [VW / 2 + (this.f * c[0]) / c[2], VH / 2 - (this.f * c[1]) / c[2], c[2]]
  }
  px(meters: number, depth: number) {
    return (this.f * meters) / Math.max(0.2, depth)
  }
  /** polygon clipped to the near plane then projected */
  poly(pts: V3[]): V2[] {
    const near = 0.2
    const cs = pts.map((p) => this.cam(p))
    const out: V3[] = []
    for (let i = 0; i < cs.length; i++) {
      const a = cs[i]
      const b = cs[(i + 1) % cs.length]
      if (a[2] >= near) out.push(a)
      if (a[2] >= near !== b[2] >= near) out.push(lerp3(a, b, (near - a[2]) / (b[2] - a[2])))
    }
    return out.map((c) => [VW / 2 + (this.f * c[0]) / c[2], VH / 2 - (this.f * c[1]) / c[2]])
  }
  /** segment clipped to the near plane then projected */
  segment(a: V3, b: V3): [V2, V2] | null {
    const near = 0.2
    let ca = this.cam(a)
    let cb = this.cam(b)
    if (ca[2] < near && cb[2] < near) return null
    if (ca[2] < near) ca = lerp3(ca, cb, (near - ca[2]) / (cb[2] - ca[2]))
    if (cb[2] < near) cb = lerp3(cb, ca, (near - cb[2]) / (ca[2] - cb[2]))
    const p = (c: V3): V2 => [VW / 2 + (this.f * c[0]) / c[2], VH / 2 - (this.f * c[1]) / c[2]]
    return [p(ca), p(cb)]
  }
  /** is a point on the far side of the net, seen from the camera? */
  behindNet(x: number) {
    return Math.sign(x - COURT.NET) !== Math.sign(this.pos[0] - COURT.NET)
  }
}

function fillPoly(ctx: CanvasRenderingContext2D, pts: V2[], color: string | CanvasGradient) {
  if (pts.length < 3) return
  ctx.beginPath()
  ctx.moveTo(pts[0][0], pts[0][1])
  for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1])
  ctx.closePath()
  ctx.fillStyle = color
  ctx.fill()
}

/** circle on the floor (or at height z) */
export function groundCircle(v: View, c: V2, r: number, z = 0, n = 32): V2[] {
  const pts: V3[] = []
  for (let k = 0; k < n; k++) {
    const a = (k / n) * Math.PI * 2
    pts.push([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a), z])
  }
  return v.poly(pts)
}

export function courtCorners(v: View): V2[] {
  const { L, W } = COURT
  return (
    [
      [0, 0, 0],
      [L, 0, 0],
      [L, W, 0],
      [0, W, 0],
    ] as V3[]
  ).map((p) => {
    const q = v.project(p)
    return q ? ([q[0], q[1]] as V2) : ([0, 0] as V2)
  })
}

// ------------------------------------------------------------------ poses (COCO 17)
export const BONES: [number, number][] = [
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
]

export interface Pose {
  joints: V3[]
  racket: { grip: V3; head: V3; d: V3; n: V3 }
  facing: V2
}

type Key3 = [V3, V3] // wrist offset (forward, right, up) from the right shoulder, racket direction
const SWINGS: Record<'over' | 'side' | 'under' | 'kill', Key3[]> = {
  over: [
    [
      [-0.22, 0.14, 0.28],
      [-0.2, 0.1, -1],
    ],
    [
      [0.15, 0.06, 0.56],
      [0.35, 0, 1],
    ],
    [
      [0.32, -0.4, -0.12],
      [0.6, -0.4, -0.7],
    ],
  ],
  side: [
    [
      [-0.12, 0.5, -0.02],
      [-0.5, 0.6, 0.4],
    ],
    [
      [0.42, 0.42, -0.04],
      [0.6, 0.5, 0.3],
    ],
    [
      [0.36, -0.26, 0.04],
      [0.4, -0.7, 0.3],
    ],
  ],
  under: [
    [
      [0.05, 0.36, -0.42],
      [-0.3, 0.3, -0.6],
    ],
    [
      [0.46, 0.26, -0.52],
      [0.8, 0.1, -0.2],
    ],
    [
      [0.46, 0.1, -0.04],
      [0.5, 0, 0.8],
    ],
  ],
  kill: [
    [
      [0.2, 0.2, 0.36],
      [0, 0.2, 1],
    ],
    [
      [0.46, 0.15, 0.3],
      [0.8, 0, 0.2],
    ],
    [
      [0.4, -0.1, 0],
      [0.5, 0, -0.6],
    ],
  ],
}
const READY: Key3 = [
  [0.32, 0.16, -0.1],
  [0.25, 0.15, 1],
]
const SERVE_WAIT: Key3 = [
  [0.28, 0.12, -0.36],
  [0.3, -0.25, -0.6],
]
const swingOf = (s: Shot): keyof typeof SWINGS =>
  s.type === 'smash' || s.type === 'clear' || s.type === 'drop'
    ? 'over'
    : s.type === 'drive' || s.type === 'push'
      ? 'side'
      : s.type === 'net_kill'
        ? 'kill'
        : 'under'

function mixKey(a: Key3, b: Key3, u: number): Key3 {
  const s = smooth(u)
  return [lerp3(a[0], b[0], s), norm(lerp3(a[1], b[1], s))]
}

export function poseOf(m: Match, pi: number, t: number, sh: ShuttleState | null): Pose {
  const pl = m.players[pi]
  const [x, y] = playerPos(pl, t)
  const [x2, y2] = playerPos(pl, t + 0.05)
  const vel: V2 = [(x2 - x) / 0.05, (y2 - y) / 0.05]
  const speed = Math.hypot(vel[0], vel[1])
  const H = pl.height
  const netDir: V2 = [pl.side === 0 ? 1 : -1, 0]
  const rally = rallyAt(m, t)
  // face the net, turned towards the shuttle while it is in play
  let fx = netDir[0]
  let fy = netDir[1]
  if (sh && sh.flying && !(rally && t < rally.serve)) {
    const dx = sh.pos[0] - x
    const dy = sh.pos[1] - y
    const l = Math.hypot(dx, dy) || 1
    fx += (0.9 * dx) / l
    fy += (0.9 * dy) / l
  }
  const fl = Math.hypot(fx, fy) || 1
  const f: V3 = [fx / fl, fy / fl, 0]
  const r: V3 = [f[1], -f[0], 0]
  const at = (base: V3, a: number, b: number, z: number): V3 => add(base, add(add(mul(f, a), mul(r, b)), [0, 0, z]))

  // the shot this player is about to play / has just played
  let swing: Shot | null = null
  let q = 2
  for (const s of rally?.shots ?? []) {
    if (s.hitter !== pi) continue
    const qq = (t - s.t0) / 0.42
    if (qq > -1 && qq < 1 && Math.abs(qq) < Math.abs(q)) {
      swing = s
      q = qq
    }
  }
  const env = swing ? smooth((1 - Math.abs(q)) / 0.4) : 0
  const low = swing && swing.p0[2] < 1.15 && swing.type !== 'serve_short' && swing.type !== 'serve_long'
  const lunge = low ? env : 0
  const jump =
    swing && swing.type === 'smash' && swing.p0[2] > 2.6
      ? Math.max(0, Math.sin(((q + 0.6) / 1.2) * Math.PI)) * 0.22 * env
      : 0
  const ready = rally && t > rally.serve - 0.3 && t < rally.end ? 1 : 0.4

  // legs: running stride from the distance covered
  const phase = (sampleAt(pl.dist, t) * Math.PI) / 0.85
  const run = Math.min(1, speed / 2.2)
  const mv: V3 = speed > 0.05 ? [vel[0] / speed, vel[1] / speed, 0] : f
  const base: V3 = [x, y, jump]
  const hipZ = 0.52 * H - 0.07 * ready - 0.16 * lunge
  const hipC = at(base, -0.05 * lunge, 0, hipZ)
  const footW = 0.2 + 0.07 * ready
  const sw = Math.sin(phase) * 0.3 * run
  let ankL = add(at(base, 0.04, -footW, 0.08 + Math.max(0, Math.cos(phase)) * 0.12 * run), mul(mv, sw))
  let ankR = add(at(base, -0.04, footW, 0.08 + Math.max(0, -Math.cos(phase)) * 0.12 * run), mul(mv, -sw))
  ankR = lerp3(ankR, at(base, 0.75, 0.3, 0.08), lunge)
  ankL = lerp3(ankL, at(base, -0.35, -0.22, 0.08), lunge * 0.8)
  const hipL = add(hipC, mul(r, -0.11))
  const hipR = add(hipC, mul(r, 0.11))
  const knee = (hip: V3, ank: V3): V3 => add(lerp3(hip, ank, 0.5), add(mul(f, 0.07 + 0.08 * ready), [0, 0, 0.02]))
  const kneeL = knee(hipL, ankL)
  const kneeR = knee(hipR, ankR)

  // trunk, leaning forward when ready
  const lean = 0.05 * ready + 0.12 * lunge
  const shoC = add(hipC, add(mul(f, lean), [0, 0, 0.29 * H]))
  const shoL = add(shoC, mul(r, -0.19))
  const shoR = add(shoC, mul(r, 0.19))
  const head = add(shoC, add(mul(f, 0.03 + lean * 0.4), [0, 0, 0.13 * H]))

  // racket arm
  let k: Key3 = READY
  if (rally && t < rally.serve && rally.server === pi) k = SERVE_WAIT
  if (swing) {
    const ks = SWINGS[swingOf(swing)]
    const seq: [number, Key3][] = [
      [-1, READY],
      [-0.55, ks[0]],
      [0, ks[1]],
      [0.55, ks[2]],
      [1, READY],
    ]
    for (let i = 0; i < seq.length - 1; i++) {
      if (q >= seq[i][0] && q <= seq[i + 1][0]) {
        k = mixKey(seq[i][1], seq[i + 1][1], (q - seq[i][0]) / (seq[i + 1][0] - seq[i][0]))
        break
      }
    }
  }
  const wrR = at(shoR, k[0][0], k[0][1], k[0][2])
  const elbR = add(lerp3(shoR, wrR, 0.5), add(mul(r, 0.08), [0, 0, -0.06]))
  const d = norm(add(add(mul(f, k[1][0]), mul(r, k[1][1])), [0, 0, k[1][2]]))
  // free arm: balance, up during overhead shots, holding the shuttle before the serve
  const over = swing && swingOf(swing) === 'over' ? env : 0
  let wrL = lerp3(at(shoL, 0.22, -0.12, -0.36), at(shoL, 0.28, -0.06, 0.4), over)
  if (rally && t < rally.serve && rally.server === pi) wrL = at(base, 0.36, -0.12, 0.97 - jump)
  const elbL = add(lerp3(shoL, wrL, 0.5), add(mul(r, -0.08), [0, 0, -0.05]))

  const nose = add(head, mul(f, 0.1))
  const joints: V3[] = [
    nose,
    add(add(head, mul(f, 0.08)), add(mul(r, -0.035), [0, 0, 0.03])),
    add(add(head, mul(f, 0.08)), add(mul(r, 0.035), [0, 0, 0.03])),
    add(head, mul(r, -0.075)),
    add(head, mul(r, 0.075)),
    shoL,
    shoR,
    elbL,
    elbR,
    wrL,
    wrR,
    hipL,
    hipR,
    kneeL,
    kneeR,
    ankL,
    ankR,
  ]
  const n = norm(cross(d, f))
  return { joints, racket: { grip: wrR, head: add(wrR, mul(d, 0.5)), d, n }, facing: [f[0], f[1]] }
}

// ------------------------------------------------------------------ the "video"
export interface Look {
  shirts: string[]
  shorts: string[]
  skins: string[]
}
export const DEFAULT_LOOK: Look = {
  shirts: ['#f2f4f7', '#ff8a3d', '#22262e', '#7c4dff'],
  shorts: ['#1d2b53', '#1d2b53', '#111317', '#2b2d42'],
  skins: ['#e0ac80', '#c68642', '#8d5524', '#f1c27d'],
}

export interface Frame {
  view: View
  poses: Pose[]
  shuttle: ShuttleState | null
}

export class SceneRenderer {
  view: View
  private bg: HTMLCanvasElement | null = null
  private net: HTMLCanvasElement | null = null
  private grain: HTMLCanvasElement | null = null
  private cacheKey = ''

  constructor(
    camera: CameraKey = 'broadcast',
    public look: Look = DEFAULT_LOOK,
  ) {
    this.view = new View(camera)
  }

  setCamera(key: CameraKey) {
    if (key !== this.view.key) this.view = new View(key)
  }

  /** static layers drawn once per camera and canvas size */
  private layers(ctx: CanvasRenderingContext2D) {
    const w = ctx.canvas.width
    const h = ctx.canvas.height
    const k = `${this.view.key}:${w}x${h}`
    if (k === this.cacheKey && this.bg && this.net) return
    this.cacheKey = k
    const make = () => {
      const c = document.createElement('canvas')
      c.width = w
      c.height = h
      const x = c.getContext('2d')!
      x.setTransform(w / VW, 0, 0, h / VH, 0, 0)
      return [c, x] as const
    }
    const [bg, bx] = make()
    this.drawHall(bx)
    this.bg = bg
    const [net, nx] = make()
    this.drawNet(nx)
    this.net = net
    if (!this.grain) {
      const g = document.createElement('canvas')
      g.width = g.height = 128
      const gx = g.getContext('2d')!
      const img = gx.createImageData(128, 128)
      for (let i = 0; i < img.data.length; i += 4) {
        const v = Math.random() * 255
        img.data[i] = img.data[i + 1] = img.data[i + 2] = v
        img.data[i + 3] = 255
      }
      gx.putImageData(img, 0, 0)
      this.grain = g
    }
  }

  private drawHall(ctx: CanvasRenderingContext2D) {
    const v = this.view
    const X0 = -7
    const X1 = 20.4
    const Y0 = -10
    const Y1 = 16
    const Z = 9
    ctx.fillStyle = '#101820'
    ctx.fillRect(0, 0, VW, VH)
    // walls, ceiling, floor of a convex room: seen from inside, faces never overlap
    const wall = '#27466b'
    fillPoly(
      ctx,
      v.poly([
        [X0, Y0, 0],
        [X1, Y0, 0],
        [X1, Y0, Z],
        [X0, Y0, Z],
      ]),
      '#22405f',
    )
    fillPoly(
      ctx,
      v.poly([
        [X0, Y1, 0],
        [X1, Y1, 0],
        [X1, Y1, Z],
        [X0, Y1, Z],
      ]),
      wall,
    )
    fillPoly(
      ctx,
      v.poly([
        [X1, Y0, 0],
        [X1, Y1, 0],
        [X1, Y1, Z],
        [X1, Y0, Z],
      ]),
      '#2c4f78',
    )
    fillPoly(
      ctx,
      v.poly([
        [X0, Y0, 0],
        [X0, Y1, 0],
        [X0, Y1, Z],
        [X0, Y0, Z],
      ]),
      '#2c4f78',
    )
    fillPoly(
      ctx,
      v.poly([
        [X0, Y0, Z],
        [X1, Y0, Z],
        [X1, Y1, Z],
        [X0, Y1, Z],
      ]),
      '#16222e',
    )
    // dark lower band and advertising boards along the walls
    const boards = ['#0f2a44', '#16385a', '#0f2a44', '#c7472f', '#0f2a44', '#16385a']
    for (const [a, b, fixed, axis] of [
      [X0, X1, Y1, 'x'],
      [Y0, Y1, X1, 'y'],
      [X0, X1, Y0, 'x'],
      [Y0, Y1, X0, 'y'],
    ] as const) {
      fillPoly(
        ctx,
        v.poly(
          axis === 'x'
            ? [
                [a, fixed, 0],
                [b, fixed, 0],
                [b, fixed, 1.3],
                [a, fixed, 1.3],
              ]
            : [
                [fixed, a, 0],
                [fixed, b, 0],
                [fixed, b, 1.3],
                [fixed, a, 1.3],
              ],
        ),
        '#152a40',
      )
      const n = 6
      for (let i = 0; i < n; i++) {
        const s0 = a + ((b - a) * i) / n + 0.15
        const s1 = a + ((b - a) * (i + 1)) / n - 0.15
        fillPoly(
          ctx,
          v.poly(
            axis === 'x'
              ? [
                  [s0, fixed, 0.1],
                  [s1, fixed, 0.1],
                  [s1, fixed, 0.9],
                  [s0, fixed, 0.9],
                ]
              : [
                  [fixed, s0, 0.1],
                  [fixed, s1, 0.1],
                  [fixed, s1, 0.9],
                  [fixed, s0, 0.9],
                ],
          ),
          boards[i % boards.length],
        )
      }
    }
    // ceiling lights
    ctx.save()
    ctx.shadowColor = 'rgba(255,255,240,0.9)'
    ctx.shadowBlur = 18
    for (let x = X0 + 2; x < X1 - 1; x += 4.2) {
      for (let y = Y0 + 3; y < Y1 - 2; y += 5.5) {
        fillPoly(
          ctx,
          v.poly([
            [x, y, Z - 0.05],
            [x + 1.6, y, Z - 0.05],
            [x + 1.6, y + 0.5, Z - 0.05],
            [x, y + 0.5, Z - 0.05],
          ]),
          '#fdfbea',
        )
      }
    }
    ctx.restore()
    // wooden floor with planks
    fillPoly(
      ctx,
      v.poly([
        [X0, Y0, 0],
        [X1, Y0, 0],
        [X1, Y1, 0],
        [X0, Y1, 0],
      ]),
      '#a8703f',
    )
    ctx.strokeStyle = 'rgba(70,40,20,0.22)'
    ctx.lineWidth = 1
    for (let y = Y0; y <= Y1; y += 0.6) {
      const s = v.segment([X0, y, 0], [X1, y, 0])
      if (!s) continue
      ctx.beginPath()
      ctx.moveTo(s[0][0], s[0][1])
      ctx.lineTo(s[1][0], s[1][1])
      ctx.stroke()
    }
    // court mat and its lines
    const { L, W, NET, SHORT, LONG_D, SINGLES } = COURT
    fillPoly(
      ctx,
      v.poly([
        [-1.7, -1.4, 0],
        [L + 1.7, -1.4, 0],
        [L + 1.7, W + 1.4, 0],
        [-1.7, W + 1.4, 0],
      ]),
      '#1c7049',
    )
    fillPoly(
      ctx,
      v.poly([
        [0, 0, 0],
        [L, 0, 0],
        [L, W, 0],
        [0, W, 0],
      ]),
      '#20794f',
    )
    const line = (a: V3, b: V3) => {
      const pa = v.project(a)
      const pb = v.project(b)
      if (!pa || !pb) return
      ctx.lineWidth = Math.max(1, v.px(0.045, (pa[2] + pb[2]) / 2))
      ctx.beginPath()
      ctx.moveTo(pa[0], pa[1])
      ctx.lineTo(pb[0], pb[1])
      ctx.stroke()
    }
    ctx.strokeStyle = '#eef3ee'
    ctx.lineCap = 'butt'
    for (const y of [0, SINGLES, W - SINGLES, W]) line([0, y, 0], [L, y, 0])
    for (const x of [0, LONG_D, NET - SHORT, NET + SHORT, L - LONG_D, L]) line([x, 0, 0], [x, W, 0])
    line([0, W / 2, 0], [NET - SHORT, W / 2, 0])
    line([NET + SHORT, W / 2, 0], [L, W / 2, 0])
  }

  private drawNet(ctx: CanvasRenderingContext2D) {
    const v = this.view
    const { W, NET } = COURT
    const top = 1.55
    const bot = 0.79
    fillPoly(
      ctx,
      v.poly([
        [NET, 0, bot],
        [NET, W, bot],
        [NET, W, top],
        [NET, 0, top],
      ]),
      'rgba(15,18,22,0.28)',
    )
    ctx.strokeStyle = 'rgba(10,12,14,0.45)'
    ctx.lineWidth = 0.7
    const seg = (a: V3, b: V3) => {
      const pa = v.project(a)
      const pb = v.project(b)
      if (!pa || !pb) return
      ctx.beginPath()
      ctx.moveTo(pa[0], pa[1])
      ctx.lineTo(pb[0], pb[1])
      ctx.stroke()
    }
    for (let y = 0; y <= W + 1e-6; y += 0.12) seg([NET, y, bot], [NET, y, top])
    for (let z = bot; z <= top; z += 0.1) seg([NET, 0, z], [NET, W, z])
    // white tape and posts
    const a = v.project([NET, 0, top])
    const b = v.project([NET, W, top])
    if (a && b) {
      ctx.strokeStyle = '#f5f7f5'
      ctx.lineWidth = Math.max(1.5, v.px(0.07, (a[2] + b[2]) / 2))
      ctx.beginPath()
      ctx.moveTo(a[0], a[1])
      ctx.lineTo(b[0], b[1])
      ctx.stroke()
    }
    for (const y of [-0.02, W + 0.02]) {
      const p0 = v.project([NET, y, 0])
      const p1 = v.project([NET, y, top + 0.02])
      if (!p0 || !p1) continue
      ctx.strokeStyle = '#1b3a8a'
      ctx.lineWidth = Math.max(2, v.px(0.05, p0[2]))
      ctx.lineCap = 'round'
      ctx.beginPath()
      ctx.moveTo(p0[0], p0[1])
      ctx.lineTo(p1[0], p1[1])
      ctx.stroke()
      fillPoly(ctx, groundCircle(v, [NET, y], 0.18, 0, 16), '#132a66')
    }
  }

  /** draws the frame at time t, returns what the HUD needs */
  draw(ctx: CanvasRenderingContext2D, m: Match, t: number): Frame {
    const v = this.view
    this.layers(ctx)
    const w = ctx.canvas.width
    const h = ctx.canvas.height
    ctx.save()
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.drawImage(this.bg!, 0, 0)
    ctx.restore()

    const sh = shuttleAt(m, t)
    const poses = m.players.map((_, i) => poseOf(m, i, t, sh))
    // soft shadows on the floor
    for (const p of m.players) {
      const [x, y] = playerPos(p, t)
      fillPoly(ctx, groundCircle(v, [x + 0.12, y + 0.06], 0.36, 0.002, 20), 'rgba(0,0,0,0.28)')
    }
    if (sh && sh.pos[2] < 4) {
      fillPoly(ctx, groundCircle(v, [sh.pos[0], sh.pos[1]], 0.05, 0.002, 10), `rgba(0,0,0,${0.35 - sh.pos[2] * 0.07})`)
    }
    type Item = { depth: number; behind: boolean; draw: () => void }
    const items: Item[] = m.players.map((pl, i) => {
      const [x, y] = playerPos(pl, t)
      const c = v.cam([x, y, 1])
      return { depth: c[2], behind: v.behindNet(x), draw: () => this.drawPlayer(ctx, poses[i], i) }
    })
    if (sh) {
      const c = v.cam(sh.pos)
      items.push({ depth: c[2], behind: v.behindNet(sh.pos[0]), draw: () => this.drawShuttle(ctx, sh) })
    }
    const order = (a: Item, b: Item) => b.depth - a.depth
    for (const it of items.filter((i) => i.behind).sort(order)) it.draw()
    ctx.save()
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.drawImage(this.net!, 0, 0)
    ctx.restore()
    for (const it of items.filter((i) => !i.behind).sort(order)) it.draw()

    // camera look: vignette and grain
    ctx.save()
    const g = ctx.createRadialGradient(VW / 2, VH / 2, VH * 0.35, VW / 2, VH / 2, VW * 0.75)
    g.addColorStop(0, 'rgba(0,0,0,0)')
    g.addColorStop(1, 'rgba(0,0,0,0.45)')
    ctx.fillStyle = g
    ctx.fillRect(0, 0, VW, VH)
    if (this.grain) {
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.globalAlpha = 0.045
      ctx.globalCompositeOperation = 'overlay'
      const pat = ctx.createPattern(this.grain, 'repeat')
      if (pat) {
        const ox = Math.floor(Math.random() * 128)
        const oy = Math.floor(Math.random() * 128)
        ctx.translate(-ox, -oy)
        ctx.fillStyle = pat
        ctx.fillRect(0, 0, w + 128, h + 128)
      }
    }
    ctx.restore()
    return { view: v, poses, shuttle: sh }
  }

  private drawPlayer(ctx: CanvasRenderingContext2D, pose: Pose, i: number) {
    const v = this.view
    const J = pose.joints
    const P = J.map((p) => v.project(p))
    if (P.some((p) => !p)) return
    const pt = (k: number) => P[k] as [number, number, number]
    const shirt = this.look.shirts[i % this.look.shirts.length]
    const shorts = this.look.shorts[i % this.look.shorts.length]
    const skin = this.look.skins[i % this.look.skins.length]
    type Part = { depth: number; draw: () => void }
    const parts: Part[] = []
    const limb = (a: number, b: number, width: number, color: string, shade = 0) => {
      const pa = pt(a)
      const pb = pt(b)
      parts.push({
        depth: (pa[2] + pb[2]) / 2,
        draw: () => {
          ctx.strokeStyle = shade ? shadeHex(color, shade) : color
          ctx.lineWidth = Math.max(1.5, v.px(width, (pa[2] + pb[2]) / 2))
          ctx.lineCap = 'round'
          ctx.beginPath()
          ctx.moveTo(pa[0], pa[1])
          ctx.lineTo(pb[0], pb[1])
          ctx.stroke()
        },
      })
    }
    // which side of the body is further from the camera: darker
    const farL = pt(5)[2] > pt(6)[2]
    limb(11, 13, 0.15, shorts, farL ? -0.25 : 0)
    limb(12, 14, 0.15, shorts, farL ? 0 : -0.25)
    limb(13, 15, 0.1, skin, farL ? -0.2 : 0)
    limb(14, 16, 0.1, skin, farL ? 0 : -0.2)
    limb(5, 7, 0.1, shirt, farL ? -0.2 : 0)
    limb(6, 8, 0.1, shirt, farL ? 0 : -0.2)
    limb(7, 9, 0.075, skin, farL ? -0.2 : 0)
    limb(8, 10, 0.075, skin, farL ? 0 : -0.2)
    // shoes
    for (const k of [15, 16]) {
      const p = pt(k)
      parts.push({
        depth: p[2] + 0.01,
        draw: () => {
          ctx.fillStyle = '#f4f4f4'
          ctx.beginPath()
          ctx.ellipse(p[0], p[1] + v.px(0.03, p[2]), v.px(0.09, p[2]), v.px(0.05, p[2]), 0, 0, Math.PI * 2)
          ctx.fill()
        },
      })
    }
    // torso
    const torsoDepth = (pt(5)[2] + pt(6)[2] + pt(11)[2] + pt(12)[2]) / 4
    parts.push({
      depth: torsoDepth,
      draw: () => {
        const q = [pt(5), pt(6), pt(12), pt(11)]
        ctx.fillStyle = shirt
        ctx.strokeStyle = shirt
        ctx.lineJoin = 'round'
        ctx.lineWidth = Math.max(2, v.px(0.12, torsoDepth))
        ctx.beginPath()
        ctx.moveTo(q[0][0], q[0][1])
        for (const p of q.slice(1)) ctx.lineTo(p[0], p[1])
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
        // shorts top
        const hl = pt(11)
        const hr = pt(12)
        ctx.strokeStyle = shorts
        ctx.lineWidth = Math.max(2, v.px(0.16, torsoDepth))
        ctx.lineCap = 'round'
        ctx.beginPath()
        ctx.moveTo(hl[0], hl[1])
        ctx.lineTo(hr[0], hr[1])
        ctx.stroke()
      },
    })
    // head
    const hc = v.project(lerp3(J[3], J[4], 0.5))
    if (hc) {
      parts.push({
        depth: hc[2] - 0.02,
        draw: () => {
          const rr = v.px(0.11, hc[2])
          ctx.fillStyle = skin
          ctx.beginPath()
          ctx.arc(hc[0], hc[1], rr, 0, Math.PI * 2)
          ctx.fill()
          ctx.fillStyle = '#1b1410'
          ctx.beginPath()
          ctx.arc(hc[0], hc[1] - rr * 0.15, rr * 1.02, Math.PI * 1.05, Math.PI * 1.95)
          ctx.fill()
        },
      })
    }
    // racket: shaft and head (a circle in the plane of the swing)
    const rk = pose.racket
    const g = v.project(rk.grip)
    const hd = v.project(rk.head)
    if (g && hd) {
      parts.push({
        depth: (g[2] + hd[2]) / 2 - 0.01,
        draw: () => {
          ctx.strokeStyle = '#2b2b2b'
          ctx.lineWidth = Math.max(1, v.px(0.018, g[2]))
          ctx.beginPath()
          ctx.moveTo(g[0], g[1])
          ctx.lineTo(hd[0], hd[1])
          ctx.stroke()
          const ring: V3[] = []
          for (let k = 0; k < 14; k++) {
            const a = (k / 14) * Math.PI * 2
            ring.push(add(add(rk.head, mul(rk.d, 0.13 * Math.cos(a) + 0.12)), mul(rk.n, 0.1 * Math.sin(a))))
          }
          const pr = v.poly(ring)
          if (pr.length > 2) {
            ctx.beginPath()
            ctx.moveTo(pr[0][0], pr[0][1])
            for (const p of pr.slice(1)) ctx.lineTo(p[0], p[1])
            ctx.closePath()
            ctx.fillStyle = 'rgba(240,240,240,0.18)'
            ctx.fill()
            ctx.strokeStyle = '#d8323c'
            ctx.lineWidth = Math.max(1, v.px(0.02, hd[2]))
            ctx.stroke()
          }
        },
      })
    }
    parts.sort((a, b) => b.depth - a.depth)
    for (const p of parts) p.draw()
  }

  private drawShuttle(ctx: CanvasRenderingContext2D, sh: ShuttleState) {
    const v = this.view
    const p = v.project(sh.pos)
    if (!p) return
    const r = Math.max(1.6, v.px(0.035, p[2]))
    ctx.fillStyle = '#fbfbf6'
    ctx.beginPath()
    ctx.arc(p[0], p[1], r, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = 'rgba(255,255,255,0.55)'
    ctx.beginPath()
    ctx.arc(p[0], p[1] - r * 0.6, r * 1.25, 0, Math.PI * 2)
    ctx.fill()
  }
}

function shadeHex(hex: string, k: number): string {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
  const out = c.map((v) => Math.round(k < 0 ? v * (1 + k) : v + (255 - v) * k))
  return `rgb(${out[0]},${out[1]},${out[2]})`
}

export function playerBox(v: View, pose: Pose): [number, number, number, number] | null {
  let x0 = Infinity
  let y0 = Infinity
  let x1 = -Infinity
  let y1 = -Infinity
  for (const j of [...pose.joints, pose.racket.head]) {
    const p = v.project(j)
    if (!p) return null
    x0 = Math.min(x0, p[0])
    y0 = Math.min(y0, p[1])
    x1 = Math.max(x1, p[0])
    y1 = Math.max(y1, p[1])
  }
  const pad = 6
  return [x0 - pad, y0 - pad * 2, x1 - x0 + pad * 2, y1 - y0 + pad * 3]
}
