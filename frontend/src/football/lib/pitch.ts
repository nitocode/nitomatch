/**
 * The pitch seen from above, drawn on a canvas: the live top view over the video, the heatmaps, the player card.
 * Same drawing as the `minimap` step of the engine (backend/nitomatch/sports/football/minimap.py): the camera's
 * side of the pitch at the bottom. Pitch metres: x along the length, y across.
 */
import { i18n } from '../../i18n'
import type { MatchEvent, Row } from './api'

type XY = [number, number]
type Ctx = CanvasRenderingContext2D

export interface Dot {
  x: number
  y: number
  colour: string
  label?: string
  keeper?: boolean
  /** not seen right now: drawn lighter, where they most likely are */
  lost?: boolean
}

/** Something that just happened, for the overlay; `age` goes from 0 to 1 while it is shown. */
export interface ShownAction {
  kind: string
  start: XY | null
  end: XY | null
  colour: string
  age: number
}

export interface PitchStyle {
  grass?: string
  lines?: string
  camera?: boolean
  fill?: boolean
}

export interface TopView {
  width: number
  height: number
  scale: number
  margin: number
  /** whether the pitch is drawn turned round, so that the camera's side is at the bottom */
  turn: boolean
  px: (x: number, y: number) => XY
  drawPitch: (ctx: Ctx, style?: PitchStyle) => void
  drawPlayers: (ctx: Ctx, players: Dot[], ball?: XY | null, trail?: XY[], labels?: boolean) => void
  drawOverlay: (
    ctx: Ctx,
    scene: {
      players: Dot[]
      ball?: XY | null
      trail?: XY[]
      labels?: boolean
      actions?: ShownAction[]
      opacity?: number
    },
  ) => void
}

const FONT = 'Bahnschrift, "DIN Alternate", "Segoe UI", system-ui, -apple-system, sans-serif'

export function topView({
  length,
  width,
  goal = 3,
  widthPx,
  cameraXY = null,
}: {
  length: number
  width: number
  goal?: number
  widthPx: number
  cameraXY?: XY | null
}): TopView {
  const margin = Math.max(8, Math.round(widthPx / 30))
  const scale = (widthPx - 2 * margin) / length
  const heightPx = Math.round(width * scale + 2 * margin)
  const turn = !!cameraXY && cameraXY[1] < width / 2

  const px = (x: number, y: number): XY => {
    if (turn) {
      x = length - x
      y = width - y
    }
    return [margin + x * scale, margin + y * scale]
  }

  function drawPitch(
    ctx: Ctx,
    { grass = '#2e7834', lines = 'rgba(255,255,255,0.9)', camera = true, fill = true }: PitchStyle = {},
  ) {
    if (fill) {
      ctx.fillStyle = grass
      ctx.fillRect(0, 0, widthPx, heightPx)
    }
    ctx.strokeStyle = lines
    ctx.lineWidth = Math.max(1, widthPx / 260)
    const [x0, y0] = px(0, 0)
    const [x1, y1] = px(length, width)
    ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0))
    line(ctx, px(length / 2, 0), px(length / 2, width))
    const [cx, cy] = px(length / 2, width / 2)
    ctx.beginPath()
    ctx.arc(cx, cy, 3 * scale, 0, 2 * Math.PI)
    ctx.stroke()
    for (const [x, out] of [
      [0, -0.8],
      [length, length + 0.8],
    ]) {
      const [ax, ay] = px(x, width / 2 - goal / 2)
      const [bx, by] = px(out, width / 2 + goal / 2)
      ctx.strokeRect(Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay))
    }
    if (camera && cameraXY) {
      // where this camera stands: a small triangle on its side
      const [tx] = px(Math.min(Math.max(cameraXY[0], 0), length), width)
      const tip = heightPx - 2
      ctx.fillStyle = lines
      ctx.beginPath()
      ctx.moveTo(tx, tip - 7)
      ctx.lineTo(tx - 5, tip)
      ctx.lineTo(tx + 5, tip)
      ctx.fill()
    }
  }

  function drawPlayers(ctx: Ctx, players: Dot[], ball: XY | null = null, trail: XY[] = [], labels = true) {
    const r = Math.max(4, 0.55 * scale)
    if (trail.length > 1) {
      ctx.strokeStyle = 'rgba(255,190,0,0.8)'
      ctx.lineWidth = 1.5
      ctx.beginPath()
      trail.forEach(([x, y], k) => {
        const [a, b] = px(x, y)
        if (k) ctx.lineTo(a, b)
        else ctx.moveTo(a, b)
      })
      ctx.stroke()
    }
    ctx.font = `600 ${Math.max(9, Math.round(widthPx / 42))}px ${FONT}`
    ctx.textAlign = 'center'
    for (const p of players) {
      const [x, y] = px(p.x, p.y)
      ctx.fillStyle = p.colour
      disc(ctx, x, y, r)
      ctx.fill()
      ctx.strokeStyle = luminance(p.colour) > 0.6 ? '#141414' : '#f0f0f0'
      ctx.lineWidth = 1
      ctx.stroke()
      if (p.keeper) {
        ctx.strokeStyle = '#f0f0f0'
        disc(ctx, x, y, r + 3)
        ctx.stroke()
      }
      if (labels && p.label) {
        ctx.lineWidth = 3
        ctx.strokeStyle = 'rgba(0,0,0,0.85)'
        ctx.strokeText(p.label, x, y - r - 4)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(p.label, x, y - r - 4)
      }
    }
    if (ball) {
      const [x, y] = px(ball[0], ball[1])
      ctx.fillStyle = '#ffbe00'
      disc(ctx, x, y, Math.max(3, r / 2))
      ctx.fill()
      ctx.strokeStyle = '#000'
      ctx.lineWidth = 1
      ctx.stroke()
    }
  }

  // The view over the video (same design as the exported video): a see-through panel, mowed grass, thin lines;
  // players with a shadow, a ring and their name on a small label; a white ball with a fading trail; the
  // actions as they happen (arrows for passes and shots, "GOAL!" after a goal).
  function drawOverlay(
    ctx: Ctx,
    {
      players,
      ball = null,
      trail = [],
      labels = true,
      actions = [],
      opacity = 0.5,
    }: { players: Dot[]; ball?: XY | null; trail?: XY[]; labels?: boolean; actions?: ShownAction[]; opacity?: number },
  ) {
    ctx.clearRect(0, 0, widthPx, heightPx)
    const radius = margin * 0.9
    ctx.fillStyle = `rgba(30, 62, 34, ${opacity})`
    rounded(ctx, 0.5, 0.5, widthPx - 1, heightPx - 1, radius)
    ctx.fill()
    const [ax, ay] = px(0, 0)
    const [bx, by] = px(length, width)
    const left = Math.min(ax, bx)
    const top = Math.min(ay, by)
    const w = Math.abs(bx - ax)
    const h = Math.abs(by - ay)
    ctx.globalCompositeOperation = 'source-atop' // lighter bands, just as see-through
    ctx.fillStyle = 'rgb(40, 80, 46)'
    for (let k = 0; k < 8; k += 2) ctx.fillRect(left + (w * k) / 8, top, w / 8, h)
    ctx.globalCompositeOperation = 'source-over'
    ctx.strokeStyle = 'rgba(255,255,255,0.18)'
    ctx.lineWidth = 1
    rounded(ctx, 0.5, 0.5, widthPx - 1, heightPx - 1, radius)
    ctx.stroke()
    // lines
    const thin = Math.max(1, widthPx / 320)
    ctx.strokeStyle = 'rgba(255,255,255,0.7)'
    ctx.lineWidth = thin
    ctx.strokeRect(left, top, w, h)
    line(ctx, px(length / 2, 0), px(length / 2, width))
    const [cx, cy] = px(length / 2, width / 2)
    disc(ctx, cx, cy, 3 * scale)
    ctx.stroke()
    ctx.fillStyle = 'rgba(255,255,255,0.7)'
    disc(ctx, cx, cy, Math.max(1.5, 0.15 * scale))
    ctx.fill()
    for (const [x, out] of [
      [0, -0.8],
      [length, length + 0.8],
    ]) {
      // goals: a light net behind the line
      const [gx, gy] = px(x, width / 2 - goal / 2)
      const [hx, hy] = px(out, width / 2 + goal / 2)
      ctx.fillStyle = 'rgba(255,255,255,0.3)'
      ctx.fillRect(Math.min(gx, hx), Math.min(gy, hy), Math.abs(hx - gx), Math.abs(hy - gy))
      ctx.strokeRect(Math.min(gx, hx), Math.min(gy, hy), Math.abs(hx - gx), Math.abs(hy - gy))
    }
    if (cameraXY) {
      const [tx] = px(Math.min(Math.max(cameraXY[0], 0), length), width)
      const tip = heightPx - 2
      ctx.fillStyle = 'rgba(255,255,255,0.7)'
      ctx.beginPath()
      ctx.moveTo(tx, tip - 6)
      ctx.lineTo(tx - 5, tip)
      ctx.lineTo(tx + 5, tip)
      ctx.fill()
    }
    // passes and shots: arrows fading out, under the players
    for (const a of actions) {
      if (!['pass', 'shot'].includes(a.kind) || !a.start || !a.end) continue
      ctx.globalAlpha = 0.85 * (1 - a.age)
      const colour = a.kind === 'shot' ? '#f5f5f5' : a.colour
      arrow(ctx, px(...a.start), px(...a.end), colour, thin + 1)
    }
    ctx.globalAlpha = 1
    // the ball's trail, stronger near the ball
    ctx.lineCap = 'round'
    for (let k = 1; k < trail.length; k++) {
      ctx.strokeStyle = `rgba(255, 210, 90, ${(0.85 * k) / trail.length})`
      ctx.lineWidth = 2
      line(ctx, px(...trail[k - 1]), px(...trail[k]))
    }
    const r = Math.max(4, 0.5 * scale)
    ctx.font = `600 ${Math.max(9, Math.round(widthPx / 44))}px ${FONT}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    for (const p of players) {
      const [x, y] = px(p.x, p.y)
      ctx.globalAlpha = p.lost ? 0.45 : 1
      ctx.save()
      ctx.shadowColor = 'rgba(0,0,0,0.45)'
      ctx.shadowBlur = 4
      ctx.shadowOffsetY = 1
      ctx.fillStyle = p.colour
      disc(ctx, x, y, r)
      ctx.fill()
      ctx.restore()
      ctx.strokeStyle = luminance(p.colour) > 0.6 ? 'rgba(20,20,20,0.9)' : 'rgba(245,245,245,0.9)'
      ctx.lineWidth = 1.2
      disc(ctx, x, y, r)
      ctx.stroke()
      if (p.keeper) {
        ctx.strokeStyle = 'rgba(245,245,245,0.9)'
        disc(ctx, x, y, r + 2.5)
        ctx.stroke()
      }
      if (labels && p.label) pill(ctx, p.label, x, y - r - 8 - (p.keeper ? 2 : 0), 'rgba(18,18,18,0.62)', '#ffffff')
    }
    ctx.globalAlpha = 1
    if (ball) {
      const [x, y] = px(ball[0], ball[1])
      const rb = Math.max(2.5, 0.3 * scale)
      ctx.save()
      ctx.shadowColor = 'rgba(255,255,255,0.9)'
      ctx.shadowBlur = 6
      ctx.fillStyle = '#f5f5f5'
      disc(ctx, x, y, rb)
      ctx.fill()
      ctx.restore()
      ctx.strokeStyle = '#141414'
      ctx.lineWidth = 0.8
      disc(ctx, x, y, rb)
      ctx.stroke()
    }
    // what just happened, on top
    for (const a of actions) {
      if (!['goal', 'save'].includes(a.kind)) continue
      ctx.globalAlpha = Math.min(1, 0.9 * (1 - a.age / 2))
      ctx.font = `800 ${Math.max(12, Math.round(widthPx / 26))}px ${FONT}`
      const fill = a.kind === 'goal' ? a.colour : 'rgba(18,18,18,0.8)'
      const text = i18n.global.t(a.kind === 'goal' ? 'football.overlay.goal' : 'football.overlay.save')
      pill(
        ctx,
        text,
        widthPx / 2,
        margin + 10,
        fill,
        a.kind === 'goal' && luminance(a.colour) > 0.6 ? '#141414' : '#ffffff',
      )
    }
    ctx.globalAlpha = 1
    ctx.textBaseline = 'alphabetic'
  }

  return { width: widthPx, height: heightPx, scale, margin, px, drawPitch, drawPlayers, drawOverlay, turn }
}

function disc(ctx: Ctx, x: number, y: number, r: number) {
  ctx.beginPath()
  ctx.arc(x, y, r, 0, 2 * Math.PI)
}

function rounded(ctx: Ctx, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.closePath()
}

/** text on a small rounded label centred on (x, y); the font is the context's */
function pill(ctx: Ctx, text: string, x: number, y: number, fill: string, ink: string) {
  const m = ctx.measureText(text)
  const th = (m.actualBoundingBoxAscent || 8) + (m.actualBoundingBoxDescent || 2)
  const pad = Math.max(2, th / 3)
  const w = m.width + 2 * pad
  const h = th + 2 * pad
  ctx.fillStyle = fill
  rounded(ctx, x - w / 2, y - h / 2, w, h, h / 2)
  ctx.fill()
  ctx.fillStyle = ink
  ctx.fillText(text, x, y + 0.5)
}

function arrow(ctx: Ctx, [ax, ay]: XY, [bx, by]: XY, colour: string, lineWidth: number) {
  const angle = Math.atan2(by - ay, bx - ax)
  const head = 4 + 2 * lineWidth
  ctx.strokeStyle = colour
  ctx.fillStyle = colour
  ctx.lineWidth = lineWidth
  ctx.beginPath()
  ctx.moveTo(ax, ay)
  ctx.lineTo(bx - head * 0.6 * Math.cos(angle), by - head * 0.6 * Math.sin(angle))
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(bx, by)
  ctx.lineTo(bx - head * Math.cos(angle - 0.45), by - head * Math.sin(angle - 0.45))
  ctx.lineTo(bx - head * Math.cos(angle + 0.45), by - head * Math.sin(angle + 0.45))
  ctx.closePath()
  ctx.fill()
}

/** seconds each kind of action stays on the overlay */
const SHOWN_S: Record<string, number> = { pass: 1.2, shot: 1.2, goal: 4, save: 2 }

/** The actions to show at match time t, for drawOverlay. */
export function actionsAt(
  events: MatchEvent[] | null | undefined,
  t: number,
  colourOf: (team: string | null | undefined) => string,
): ShownAction[] {
  const out: ShownAction[] = []
  for (const e of events || []) {
    const age = t - e.t
    const keep = SHOWN_S[e.type]
    if (!keep || age < 0 || age >= keep) continue
    out.push({
      kind: e.type,
      age: age / keep,
      colour: colourOf(e.team),
      start: e.x_m != null && e.y_m != null ? [e.x_m, e.y_m] : null,
      end: e.x_to_m != null && e.y_to_m != null ? [e.x_to_m, e.y_to_m] : null,
    })
  }
  return out
}

function line(ctx: Ctx, [ax, ay]: XY, [bx, by]: XY) {
  ctx.beginPath()
  ctx.moveTo(ax, ay)
  ctx.lineTo(bx, by)
  ctx.stroke()
}

export function luminance(hex: string): number {
  const v = parseInt(hex.slice(1), 16)
  return (0.299 * ((v >> 16) & 255) + 0.587 * ((v >> 8) & 255) + 0.114 * (v & 255)) / 255
}

/** index of the first row at or after time t (rows sorted by time) */
function firstAt(rows: Row[], t: number): number {
  let lo = 0
  let hi = rows.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (rows[mid][0] < t) lo = mid + 1
    else hi = mid
  }
  return lo
}

/**
 * Position at time t from rows [[t, x, y]] sorted by time: between the two instants around t when close, else
 * the nearest one within `hold` seconds; null when nobody saw them then.
 */
export function at(rows: Row[] | null | undefined, t: number, hold = 0.25): XY | null {
  if (!rows?.length) return null
  const lo = firstAt(rows, t)
  const before: Row | undefined = rows[lo - 1]
  const after: Row | undefined = rows[lo]
  if (before && after && after[0] - before[0] <= 2 * hold) {
    const w = (t - before[0]) / Math.max(after[0] - before[0], 1e-9)
    return [before[1] + w * (after[1] - before[1]), before[2] + w * (after[2] - before[2])]
  }
  const near = [before, after].filter((r): r is Row => !!r).sort((a, b) => Math.abs(a[0] - t) - Math.abs(b[0] - t))[0]
  return near && Math.abs(near[0] - t) <= hold ? [near[1], near[2]] : null
}

/**
 * A player at time t, never blinking: seen then -> between the two instants around t; lost for a while (hidden,
 * out of the cameras' sight) -> on the way from where they were last seen to where they are seen again (eased,
 * when that move is possible: at most 2 m + 8 m/s), else held where last seen for a few seconds.
 * `lost`: not seen right now (drawn lighter). null when nothing is known.
 */
export function placeAt(
  rows: Row[] | null | undefined,
  t: number,
  { hold = 0.25, bridge = 8, keep = 3 }: { hold?: number; bridge?: number; keep?: number } = {},
): { x: number; y: number; lost: boolean } | null {
  if (!rows?.length) return null
  const lo = firstAt(rows, t)
  const before: Row | undefined = rows[lo - 1]
  const after: Row | undefined = rows[lo]
  if (before && after) {
    const gap = after[0] - before[0]
    const w = (t - before[0]) / Math.max(gap, 1e-9)
    const far = Math.hypot(after[1] - before[1], after[2] - before[2])
    if (gap <= 2 * hold || (gap <= bridge && far <= 2 + 8 * gap)) {
      const e = gap <= 2 * hold ? w : w * w * (3 - 2 * w) // eased across a hole: no jerk at its ends
      return {
        x: before[1] + e * (after[1] - before[1]),
        y: before[2] + e * (after[2] - before[2]),
        lost: gap > 2 * hold,
      }
    }
  }
  if (before && t - before[0] <= keep) return { x: before[1], y: before[2], lost: t - before[0] > hold }
  if (after && after[0] - t <= 1) return { x: after[1], y: after[2], lost: after[0] - t > hold }
  return null
}

/** Short labels: the first name, else the shirt number read (#7), else A1, A2... per team, G and the team for a
 * goalkeeper. */
export function shortLabels(
  players: Record<string, { name?: string | null; number?: number | null; team?: string | null; role?: string | null }>,
): Record<string, string> {
  const out: Record<string, string> = {}
  const count: Record<string, number> = {}
  const order = Object.entries(players).sort(
    ([a, p], [b, q]) =>
      (p.team || '~').localeCompare(q.team || '~') ||
      Number(a.includes('-')) - Number(b.includes('-')) ||
      a.localeCompare(b),
  )
  for (const [id, p] of order) {
    if (p.name) out[id] = p.name.slice(0, 7)
    else if (p.number != null) out[id] = `#${p.number}`
    else if (p.role === 'goalkeeper') out[id] = `G${p.team || ''}`
    else {
      const t = p.team || '?'
      count[t] = (count[t] || 0) + 1
      out[id] = `${t}${count[t]}`
    }
  }
  return out
}
