// Smooth curves through key moments: rows of numbers, each at its time, joined without overshoot.

/** a moment of a movement: `v` the value of every channel; `shift`: how much later than `t` a channel gets there, so that
 * the hips lead a stroke and the wrist ends it; `sharp`: the smoothing must leave this moment as it is */
export interface Key {
  t: number
  v: number[]
  shift?: number[]
  sharp?: boolean
}

/** one channel through its moments: monotone cubic (Fritsch-Carlson), so that what waits stays still, and a movement
 * never goes past the moment it aims at */
function through(ts: number[], xs: number[], quick: boolean[]): (t: number) => number {
  const n = ts.length
  const pace = xs.slice(1).map((x, i) => (x - xs[i]) / (ts[i + 1] - ts[i]))
  const slopes = xs.map((_, i) => {
    if (i === 0 || i === n - 1) return 0
    const [a, b] = [pace[i - 1], pace[i]]
    if (a * b <= 0) return 0
    const [h0, h1] = [ts[i] - ts[i - 1], ts[i + 1] - ts[i]]
    const [w0, w1] = [2 * h1 + h0, h1 + 2 * h0]
    const slope = (w0 + w1) / (w0 / a + w1 / b)
    // a contact is met at full speed: as steep as the curve may be without going past its moments
    return quick[i] ? Math.sign(a) * Math.min(1.8 * Math.abs(slope), 2.8 * Math.min(Math.abs(a), Math.abs(b))) : slope
  })
  let i = 0
  return (t) => {
    if (t <= ts[0]) return xs[0]
    if (t >= ts[n - 1]) return xs[n - 1]
    while (i > 0 && ts[i] > t) i--
    while (ts[i + 1] < t) i++
    return hermite(xs[i], xs[i + 1], slopes[i], slopes[i + 1], ts[i + 1] - ts[i], (t - ts[i]) / (ts[i + 1] - ts[i]))
  }
}
const hermite = (a: number, b: number, sa: number, sb: number, h: number, u: number) => {
  const [u2, u3] = [u * u, u * u * u]
  return (2 * u3 - 3 * u2 + 1) * a + (u3 - 2 * u2 + u) * h * sa + (3 * u2 - 2 * u3) * b + (u3 - u2) * h * sb
}

const STEP = 1 / 240
/** Channels through key moments, drawn once over a span of time then smoothed over about `soft` seconds: no joint
 * starts or stops at once, and the sharp moments are still met exactly. */
export class Curves {
  private rows: number[][]
  constructor(
    keys: Key[],
    private t0: number,
    t1: number,
    soft: number,
  ) {
    const n = Math.ceil((t1 - t0) / STEP) + 2
    this.rows = (keys[0]?.v ?? []).map((_, c) => {
      const ts: number[] = []
      keys.forEach((k, i) => {
        const next = keys.slice(i + 1).find((o) => o.sharp)
        const at = Math.min(k.t + (k.shift?.[c] ?? 0), next ? next.t - 0.03 : Infinity)
        ts.push(i ? Math.max(ts[i - 1] + 0.01, at) : at)
      })
      const f = through(
        ts,
        keys.map((k) => k.v[c]),
        keys.map((k) => !!k.sharp),
      )
      const raw = Array.from({ length: n }, (_, i) => f(t0 + i * STEP))
      const row = blur(raw, STEP, soft)
      for (const k of keys) {
        if (!k.sharp) continue
        const at = (k.t - t0) / STEP
        const off = k.v[c] - this.read(row, at)
        const reach = (5 * soft) / STEP
        for (let i = Math.max(0, Math.ceil(at - reach)); i < Math.min(n, at + reach); i++)
          row[i] += off * (1 - ((i - at) / reach) ** 2) ** 2
      }
      return row
    })
  }
  private read(r: number[], k: number): number {
    const x = clamp(k, 0, r.length - 1.001)
    const i = Math.floor(x)
    const at = (j: number) => r[clamp(j, 0, r.length - 1)]
    return hermite(at(i), at(i + 1), (at(i + 1) - at(i - 1)) / 2, (at(i + 2) - at(i)) / 2, 1, x - i)
  }
  at(t: number): number[] {
    const k = (t - this.t0) / STEP
    return this.rows.map((r) => this.read(r, k))
  }
}

export const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))
export const mix = (a: number, b: number, u: number) => a + (b - a) * u
export const smooth = (u: number) => {
  const x = clamp(u, 0, 1)
  return x * x * (3 - 2 * x)
}

/** a row of values taken every `dt` seconds, smoothed over about `sigma` seconds */
export function blur(row: number[], dt: number, sigma: number): number[] {
  const r = Math.ceil((2.5 * sigma) / dt)
  const w = Array.from({ length: r + 1 }, (_, k) => Math.exp(-0.5 * ((k * dt) / sigma) ** 2))
  return row.map((_, i) => {
    let sum = 0
    let all = 0
    for (let k = -r; k <= r; k++) {
      const j = clamp(i + k, 0, row.length - 1)
      sum += w[Math.abs(k)] * row[j]
      all += w[Math.abs(k)]
    }
    return sum / all
  })
}
/** the middle value of the `2 r + 1` around each one: a place read wrong for a few pictures is left out */
export const median = (row: number[], r: number): number[] =>
  row.map((_, i) => {
    const near = row.slice(Math.max(0, i - r), i + r + 1).sort((a, b) => a - b)
    return near[near.length >> 1]
  })
