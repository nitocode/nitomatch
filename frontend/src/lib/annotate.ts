/**
 * Drawings on top of a picture (a capture of the 3D replay): lines, arrows, rectangles,
 * zones, free strokes and notes. Points are stored as fractions of the picture (0..1), so
 * the same drawing is painted on the screen overlay and on the full-size exported image.
 */
export type Tool = 'pen' | 'line' | 'arrow' | 'rect' | 'zone' | 'ellipse' | 'text'

export interface Shape {
  tool: Tool
  color: string
  /** 1 (thin) .. 3 (thick) */
  width: number
  /** pen: the whole stroke; text: where it starts; the others: start and end */
  pts: [number, number][]
  text?: string
}

export const TOOLS: Tool[] = ['pen', 'line', 'arrow', 'rect', 'zone', 'ellipse', 'text']
export const COLORS = ['#ffd84f', '#ff5a5f', '#4fd8ff', '#5cf2a6', '#ffffff']

/** stroke width in pixels on a picture `w` pixels wide */
const stroke = (s: Shape, w: number) => Math.max(1.5, (s.width * 2 + 1) * (w / 1000))

/** too small to be meant (a click without a drag) */
export function isEmpty(s: Shape): boolean {
  if (s.tool === 'text') return !s.text?.trim()
  const [a, b] = [s.pts[0], s.pts[s.pts.length - 1]]
  return s.pts.length < 2 || Math.hypot(b[0] - a[0], b[1] - a[1]) < 0.006
}

export function drawShape(x: CanvasRenderingContext2D, s: Shape, w: number, h: number) {
  if (!s.pts.length) return
  const p = s.pts.map(([u, v]) => [u * w, v * h] as [number, number])
  const [a, b] = [p[0], p[p.length - 1]]
  const lw = stroke(s, w)
  x.save()
  x.lineWidth = lw
  x.lineCap = x.lineJoin = 'round'
  x.strokeStyle = x.fillStyle = s.color
  // a dark edge keeps the drawing readable on the light court as on the dark hall
  x.shadowColor = 'rgba(0, 0, 0, 0.55)'
  x.shadowBlur = lw * 0.9
  switch (s.tool) {
    case 'pen':
      x.beginPath()
      x.moveTo(a[0], a[1])
      for (const q of p.slice(1)) x.lineTo(q[0], q[1])
      x.stroke()
      break
    case 'line':
    case 'arrow': {
      x.beginPath()
      x.moveTo(a[0], a[1])
      x.lineTo(b[0], b[1])
      x.stroke()
      if (s.tool === 'arrow') {
        const ang = Math.atan2(b[1] - a[1], b[0] - a[0])
        const head = Math.min(lw * 4.5, Math.hypot(b[0] - a[0], b[1] - a[1]) * 0.6)
        x.beginPath()
        x.moveTo(b[0] + Math.cos(ang) * lw, b[1] + Math.sin(ang) * lw)
        x.lineTo(b[0] - head * Math.cos(ang - 0.45), b[1] - head * Math.sin(ang - 0.45))
        x.lineTo(b[0] - head * Math.cos(ang + 0.45), b[1] - head * Math.sin(ang + 0.45))
        x.closePath()
        x.fill()
      }
      break
    }
    case 'rect':
    case 'zone': {
      const [rx, ry, rw, rh] = [
        Math.min(a[0], b[0]),
        Math.min(a[1], b[1]),
        Math.abs(b[0] - a[0]),
        Math.abs(b[1] - a[1]),
      ]
      if (s.tool === 'zone') {
        x.save()
        x.shadowColor = 'transparent'
        x.globalAlpha = 0.28
        x.fillRect(rx, ry, rw, rh)
        x.restore()
        x.setLineDash([lw * 2.5, lw * 2])
      }
      x.strokeRect(rx, ry, rw, rh)
      break
    }
    case 'ellipse': {
      const [cx, cy, ex, ey] = [
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        Math.abs(b[0] - a[0]) / 2,
        Math.abs(b[1] - a[1]) / 2,
      ]
      x.beginPath()
      x.ellipse(cx, cy, Math.max(ex, 1), Math.max(ey, 1), 0, 0, Math.PI * 2)
      x.save()
      x.shadowColor = 'transparent'
      x.globalAlpha = 0.16
      x.fill()
      x.restore()
      x.stroke()
      break
    }
    case 'text': {
      const { size, font } = textFont(s, w)
      x.font = font
      x.textBaseline = 'top'
      x.shadowBlur = 0
      x.shadowColor = 'transparent'
      const lines = (s.text ?? '').split('\n')
      const tw = Math.max(...lines.map((l) => x.measureText(l).width))
      const pad = size * 0.35
      x.fillStyle = 'rgba(8, 14, 20, 0.78)'
      x.beginPath()
      x.roundRect(a[0] - pad, a[1] - pad, tw + 2 * pad, lines.length * size * 1.25 + 2 * pad - size * 0.25, pad)
      x.fill()
      x.fillStyle = s.color
      lines.forEach((l, i) => x.fillText(l, a[0], a[1] + i * size * 1.25))
      break
    }
  }
  x.restore()
}

const textFont = (s: Shape, w: number) => {
  const size = (13 + s.width * 5) * (w / 1000)
  return { size, font: `700 ${size}px Bahnschrift, 'Segoe UI', system-ui, sans-serif` }
}

function segDist(px: number, py: number, a: [number, number], b: [number, number]) {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]]
  const len = dx * dx + dy * dy
  const u = len ? Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / len)) : 0
  return Math.hypot(px - a[0] - u * dx, py - a[1] - u * dy)
}

/** Is the point (u, v), in fractions of a picture of w x h pixels, on this drawing? */
export function hitShape(x: CanvasRenderingContext2D, s: Shape, u: number, v: number, w: number, h: number): boolean {
  if (!s.pts.length) return false
  const p = s.pts.map(([a, b]) => [a * w, b * h] as [number, number])
  const [px, py] = [u * w, v * h]
  const tol = Math.max(10, stroke(s, w) * 1.5)
  const [a, b] = [p[0], p[p.length - 1]]
  switch (s.tool) {
    case 'pen':
      return p.some((q, i) => i > 0 && segDist(px, py, p[i - 1], q) <= tol)
    case 'line':
    case 'arrow':
      return segDist(px, py, a, b) <= tol
    case 'text': {
      const { size, font } = textFont(s, w)
      x.save()
      x.font = font
      const lines = (s.text ?? '').split('\n')
      const tw = Math.max(...lines.map((l) => x.measureText(l).width))
      x.restore()
      const pad = size * 0.35
      return (
        px >= a[0] - pad && px <= a[0] + tw + pad && py >= a[1] - pad && py <= a[1] + lines.length * size * 1.25 + pad
      )
    }
    default:
      // rectangle, zone, ellipse: anywhere in the box they span
      return (
        px >= Math.min(a[0], b[0]) - tol &&
        px <= Math.max(a[0], b[0]) + tol &&
        py >= Math.min(a[1], b[1]) - tol &&
        py <= Math.max(a[1], b[1]) + tol
      )
  }
}

/** The same drawing moved by (du, dv), kept inside the picture. */
export function movedShape(s: Shape, du: number, dv: number): Shape {
  const us = s.pts.map((q) => q[0])
  const vs = s.pts.map((q) => q[1])
  du = Math.max(-Math.min(...us), Math.min(1 - Math.max(...us), du))
  dv = Math.max(-Math.min(...vs), Math.min(1 - Math.max(...vs), dv))
  return { ...s, pts: s.pts.map(([a, b]) => [a + du, b + dv] as [number, number]) }
}

export function drawShapes(x: CanvasRenderingContext2D, shapes: Shape[], w: number, h: number) {
  for (const s of shapes) drawShape(x, s, w, h)
}
