/**
 * HUD of the demo, drawn in the browser on the synthetic match. It mirrors the real HUD
 * (backend/nitobad/hud.py): same settings (lib/api HudSettings), themes, elements and
 * layout, so the demo designer behaves like the real one. The real video is still
 * rendered by the backend: this is only a look-alike for the demo and the landing page.
 */
import type { HudSettings } from '../api'
import { playerColors } from '../hud'
import {
  COURT,
  formation,
  lastShotAt,
  liveSpeed,
  playerPos,
  rallyAt,
  sampleAt,
  scoreAt,
  shuttleAt,
  type Match,
  type Rally,
  type ShotType,
  type V2,
  type V3,
} from './match'
import { BONES, groundCircle, playerBox, VH, VW, type Frame } from './render'

const STR = {
  fr: {
    rally_time: "TEMPS D'ÉCHANGE",
    rally: 'ÉCHANGE',
    shots: 'COUPS',
    shuttle: 'VOLANT',
    score: 'SCORE',
    energy: 'ÉNERGIE',
    move: 'MOUV.',
    court_map: 'CARTE DU TERRAIN',
    positions: 'POSITIONS',
    front_back: 'AVANT / ARRIÈRE',
    side_by_side: 'CÔTE À CÔTE',
    lock_on: 'VERROUILLÉ',
    searching: 'RECHERCHE',
    point: 'POINT',
    winner: 'COUP GAGNANT',
    out: 'FAUTE · OUT',
    net: 'FAUTE · FILET',
    in: 'IN',
    out_short: 'OUT',
    net_short: 'FILET',
    predicted: 'IMPACT PRÉVU',
    smash_radar: 'RADAR SMASH',
    record: 'RECORD',
  },
  en: {
    rally_time: 'RALLY TIME',
    rally: 'RALLY',
    shots: 'SHOTS',
    shuttle: 'SHUTTLE',
    score: 'SCORE',
    energy: 'STAMINA',
    move: 'MOVE',
    court_map: 'COURT MAP',
    positions: 'POSITIONS',
    front_back: 'FRONT / BACK',
    side_by_side: 'SIDE BY SIDE',
    lock_on: 'LOCK ON',
    searching: 'SEARCHING',
    point: 'POINT',
    winner: 'WINNER',
    out: 'FAULT · OUT',
    net: 'FAULT · NET',
    in: 'IN',
    out_short: 'OUT',
    net_short: 'NET',
    predicted: 'PREDICTED',
    smash_radar: 'SMASH RADAR',
    record: 'RECORD',
  },
}
/** how long the smash radar shows a speed (s), as backend hud.SMASH_RADAR_S */
const RADAR_S = 2
/** the six families (as backend events.KIND): what the smash radar and the smash speeds count */
export const KIND: Record<ShotType, ShotKind> = {
  serve_short: 'serve_short',
  serve_long: 'serve_long',
  clear: 'lift',
  lift: 'lift',
  drop: 'drop',
  net_shot: 'drop',
  block: 'drop',
  smash: 'smash',
  net_kill: 'smash',
  drive: 'drive',
  push: 'drive',
}
export type ShotKind = 'serve_short' | 'serve_long' | 'drop' | 'lift' | 'smash' | 'drive'
/** HUD labels of the strokes shown (as knowledge/shots.yaml) */
export const SHOT_LABEL: Record<ShotType, { fr: string; en: string }> = {
  serve_short: { fr: 'SERVICE COURT', en: 'SHORT SERVE' },
  serve_long: { fr: 'SERVICE LONG', en: 'LONG SERVE' },
  clear: { fr: 'DÉGAGEMENT', en: 'CLEAR' },
  drop: { fr: 'AMORTI', en: 'DROP' },
  smash: { fr: 'SMASH', en: 'SMASH' },
  drive: { fr: 'DRIVE', en: 'DRIVE' },
  push: { fr: 'POUSSETTE', en: 'PUSH' },
  lift: { fr: 'LOB', en: 'LIFT' },
  net_shot: { fr: 'FILET', en: 'NET SHOT' },
  net_kill: { fr: 'KILL', en: 'NET KILL' },
  block: { fr: 'BLOC', en: 'BLOCK' },
}
export const shotLabel = (t: ShotType, lang: 'fr' | 'en') => SHOT_LABEL[t][lang]

/** why the point was won, as the coaching engine would put it (fictive here) */
export function reasonOf(r: Rally, lang: 'fr' | 'en'): string {
  const last = r.shots[r.shots.length - 1]
  const fr = lang === 'fr'
  if (r.ending === 'out') return fr ? 'Faute directe : volant dehors' : 'Unforced error: shuttle out'
  if (r.ending === 'net') return fr ? 'Faute : volant dans le filet' : 'Error: shuttle into the net'
  switch (last.type) {
    case 'smash':
      return fr ? 'Smash gagnant : défense trop haute' : 'Smash winner: defence stood too high'
    case 'drop':
      return fr ? 'Amorti gagnant : personne au filet' : 'Drop winner: nobody at the net'
    case 'net_kill':
      return fr ? 'Kill au filet : volant trop haut' : 'Net kill: shuttle too high at the net'
    case 'drive':
      return fr ? 'Drive gagnant : zone non couverte' : 'Drive winner: open area'
    case 'clear':
    case 'lift':
      return fr ? 'Volant au fond : départ tardif' : 'Deep shot: late start'
    default:
      return fr ? 'Coup gagnant : défenseur à plus de 1,2 m' : 'Winner: defender over 1.2 m away'
  }
}

const IN_COLOR = '#5cf2a6'
const OUT_COLOR = '#ff5a5f'
const FONT = "Bahnschrift, 'DIN Alternate', 'Segoe UI', system-ui, sans-serif"

function hexRgb(h: string): [number, number, number] {
  const s = h.replace('#', '')
  return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16) || 0) as [number, number, number]
}
const rgba = (h: string, a: number) => {
  const [r, g, b] = hexRgb(h)
  return `rgba(${r},${g},${b},${a})`
}
function mixHex(a: string, b: string, t: number): string {
  const pa = hexRgb(a)
  const pb = hexRgb(b)
  return (
    '#' +
    pa
      .map((v, k) =>
        Math.round(v * (1 - t) + pb[k] * t)
          .toString(16)
          .padStart(2, '0'),
      )
      .join('')
  )
}
function lum(h: string) {
  const [r, g, b] = hexRgb(h).map((v) => {
    const c = v / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}
const contrast = (a: string, b: string) => {
  const la = lum(a)
  const lb = lum(b)
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)
}

export interface HudInput {
  hud: HudSettings
  match: Match
  frame: Frame
  t: number
  names: string[]
  teams: [string, string]
  logo?: HTMLImageElement | null
}

type Box = [number, number, number, number]

export function drawHud(ctx: CanvasRenderingContext2D, inp: HudInput) {
  new HudPainter(ctx, inp).draw()
}

class HudPainter {
  private o: HudSettings
  private k: number
  private s: (typeof STR)['fr']
  private BG: string
  private TXT: string
  private MUTED: string
  private DIM: string
  private ACC: string
  private SHUT: string
  private alpha: number
  private colors: string[]
  private labelPos = new Map<number, V2>()

  constructor(
    private ctx: CanvasRenderingContext2D,
    private inp: HudInput,
  ) {
    const o = inp.hud
    this.o = o
    this.k = (o.scale * VH) / 1080
    this.s = STR[o.lang] ?? STR.en
    this.BG = o.panel
    this.TXT = o.text
    this.MUTED = mixHex(o.text, o.panel, 0.42)
    this.DIM = mixHex(o.text, o.panel, 0.62)
    this.ACC = o.accent
    this.SHUT = o.shuttle_color
    this.alpha = o.opacity
    this.colors = playerColors(o, inp.match.mode)
  }

  S = (v: number) => v * this.k

  // ------------------------------------------------------------ primitives
  font(size: number, weight: 'bold' | 'semi' = 'bold') {
    this.ctx.font = `${weight === 'bold' ? 700 : 600} ${Math.round(size)}px ${FONT}`
  }
  text(
    str: string,
    x: number,
    y: number,
    size: number,
    color: string,
    weight: 'bold' | 'semi' = 'bold',
    align: CanvasTextAlign = 'left',
    base: CanvasTextBaseline = 'top',
    alpha = 1,
  ) {
    const c = this.ctx
    this.font(size, weight)
    c.textAlign = align
    c.textBaseline = base
    c.globalAlpha = alpha
    c.fillStyle = color
    c.fillText(str, x, y)
    c.globalAlpha = 1
  }
  width(str: string, size: number, weight: 'bold' | 'semi' = 'bold') {
    this.font(size, weight)
    return this.ctx.measureText(str).width
  }
  /** text cut with an ellipsis to fit a width */
  fit(str: string, maxW: number, size: number, weight: 'bold' | 'semi' = 'semi') {
    if (this.width(str, size, weight) <= maxW) return str
    let s = str
    while (s.length > 1 && this.width(s + '…', size, weight) > maxW) s = s.slice(0, -1)
    return s.length > 1 ? s + '…' : ''
  }
  readable(color: string) {
    for (const t of [0, 0.25, 0.45, 0.65, 0.85]) {
      const c = mixHex(color, this.TXT, t)
      if (contrast(c, this.BG) >= 3) return c
    }
    return this.TXT
  }
  rect(x: number, y: number, w: number, h: number, color: string, a: number, r = 0) {
    const c = this.ctx
    c.fillStyle = rgba(color, Math.min(1, Math.max(0, a)))
    if (r > 0) {
      c.beginPath()
      c.roundRect(x, y, w, h, r)
      c.fill()
    } else c.fillRect(x, y, w, h)
  }
  box(x: number, y: number, w: number, h: number, a = this.alpha, color = this.BG) {
    if (this.o.theme === 'broadcast') this.rect(x, y, w, h, color, a + 0.1, this.S(8))
    else if (this.o.theme === 'minimal') this.rect(x, y, w, h, color, a * 0.7)
    else this.rect(x, y, w, h, color, a)
  }
  panel(x: number, y: number, w: number, h: number, title?: string, accent = this.ACC) {
    const c = this.ctx
    const S = this.S
    if (this.o.theme === 'broadcast') {
      this.rect(x, y, w, h, this.BG, this.alpha + 0.1, S(8))
      if (title) {
        c.save()
        c.beginPath()
        c.roundRect(x, y, w, S(22), [S(8), S(8), 0, 0])
        c.fillStyle = accent
        c.fill()
        c.restore()
        this.text(title, x + S(10), y + S(4), S(13), lum(accent) > 0.4 ? '#0a1018' : '#ffffff')
      }
      return
    }
    if (this.o.theme === 'minimal') {
      this.rect(x, y, w, h, this.BG, this.alpha * 0.7)
      c.fillStyle = accent
      c.fillRect(x, y + h - Math.max(1, S(3)), w, Math.max(1, S(3)))
      if (title) this.text(title, x + S(10), y + S(6), S(13), this.MUTED, 'semi')
      return
    }
    this.rect(x, y, w, h, this.BG, this.alpha)
    c.strokeStyle = rgba(mixHex(this.BG, '#ffffff', 0.15), 0.9)
    c.lineWidth = 1
    c.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1)
    const L = S(12)
    c.strokeStyle = accent
    c.lineWidth = Math.max(1, S(2))
    c.beginPath()
    for (const [cx, cy, dx, dy] of [
      [x, y, 1, 1],
      [x + w, y, -1, 1],
      [x, y + h, 1, -1],
      [x + w, y + h, -1, -1],
    ]) {
      c.moveTo(cx + dx * L, cy)
      c.lineTo(cx, cy)
      c.lineTo(cx, cy + dy * L)
    }
    c.stroke()
    if (title) this.text(title, x + S(12), y + S(7), S(15), accent, 'semi')
  }
  bar(x: number, y: number, w: number, h: number, frac: number, color: string, segments = 0) {
    frac = Math.min(1, Math.max(0, frac))
    this.rect(x, y, w, h, '#000000', 0.5)
    const c = this.ctx
    if (segments) {
      const gap = Math.max(1, this.S(3))
      const sw = (w - gap * (segments - 1)) / segments
      const lit = Math.round(frac * segments)
      for (let k = 0; k < segments; k++) {
        const sx = x + k * (sw + gap)
        if (k < lit) {
          c.fillStyle = color
          c.fillRect(sx, y, sw, h)
        } else this.rect(sx, y, sw, h, color, 0.15)
      }
    } else if (frac > 0) {
      c.fillStyle = color
      c.fillRect(x, y, w * frac, h)
    }
  }
  poly(pts: V2[], color: string, width: number, closed = false, alpha = 1) {
    if (pts.length < 2) return
    const c = this.ctx
    c.globalAlpha = alpha
    c.strokeStyle = color
    c.lineWidth = width
    c.lineJoin = 'round'
    c.lineCap = 'round'
    c.beginPath()
    c.moveTo(pts[0][0], pts[0][1])
    for (const p of pts.slice(1)) c.lineTo(p[0], p[1])
    if (closed) c.closePath()
    c.stroke()
    c.globalAlpha = 1
  }
  project(p: V3): V2 | null {
    const q = this.inp.frame.view.project(p)
    return q ? [q[0], q[1]] : null
  }
  teamColor(side: number) {
    return this.o.team_colors[side] ?? '#ffffff'
  }

  // ------------------------------------------------------------ frame
  draw() {
    const o = this.o
    // ground layer first, then players, then panels on top
    if (o.show_labels && o.show_trails) this.trails()
    if (o.show_labels && o.show_rings) this.rings()
    if (o.show_shuttle && o.show_3d) this.shadow()
    if (o.show_events && o.show_landing) this.landing()
    if (o.show_labels && o.show_skeleton) this.skeletons()
    if (o.show_shuttle) this.shuttle()
    if (o.show_labels) this.labels()
    if (o.show_events && o.show_shot_labels) this.popups()
    this.layout()
    if (o.show_events && o.show_banner) this.banner()
  }

  // ------------------------------------------------------------ players
  private trails() {
    const { match, t } = this.inp
    match.players.forEach((pl, i) => {
      const pts: V2[] = []
      for (let k = 24; k >= 0; k--) {
        const [x, y] = playerPos(pl, t - k * 0.05)
        const p = this.project([x, y, 0])
        if (p) pts.push(p)
      }
      for (let k = 1; k < pts.length; k++) {
        this.poly([pts[k - 1], pts[k]], this.colors[i], this.S(2 + 3 * (k / pts.length)), false, (k / pts.length) * 0.8)
      }
    })
  }

  private rings() {
    const { match, t, frame } = this.inp
    const v = frame.view
    match.players.forEach((pl, i) => {
      const [x, y] = playerPos(pl, t)
      const col = this.colors[i]
      const inner = groundCircle(v, [x, y], 0.3, 0.01, 40)
      if (inner.length > 2) {
        const c = this.ctx
        c.beginPath()
        c.moveTo(inner[0][0], inner[0][1])
        for (const p of inner.slice(1)) c.lineTo(p[0], p[1])
        c.closePath()
        c.fillStyle = rgba(col, 0.18 * this.alpha + 0.08)
        c.fill()
        this.poly(inner, col, this.S(2), true, 0.55)
      }
      const outer = groundCircle(v, [x, y], 0.45, 0.01, 48)
      if (outer.length < 48) return
      const rot = Math.floor((t * 6) % 12)
      for (let a = 0; a < 4; a++) {
        const seg = []
        for (let k = 0; k <= 9; k++) seg.push(outer[(a * 12 + k + rot) % 48])
        this.poly(seg, col, this.S(3.5))
      }
    })
  }

  private skeletons() {
    const v = this.inp.frame.view
    this.inp.frame.poses.forEach((pose, i) => {
      const P = pose.joints.map((j) => v.project(j))
      const col = this.colors[i]
      for (const [a, b] of BONES) {
        const pa = P[a]
        const pb = P[b]
        if (pa && pb)
          this.poly(
            [
              [pa[0], pa[1]],
              [pb[0], pb[1]],
            ],
            col,
            this.S(3),
            false,
            0.95,
          )
      }
      this.ctx.fillStyle = '#ffffff'
      for (const p of P) {
        if (!p) continue
        this.ctx.beginPath()
        this.ctx.arc(p[0], p[1], this.S(3.2), 0, Math.PI * 2)
        this.ctx.fill()
      }
    })
  }

  private labels() {
    const { match, t, frame, names } = this.inp
    const S = this.S
    const o = this.o
    const w = S(150)
    const h = o.show_energy ? S(34) : S(26)
    type L = { i: number; x: number; y: number; depth: number }
    const ls: L[] = []
    match.players.forEach((pl, i) => {
      const head = frame.poses[i].joints[0]
      const q = frame.view.project([head[0], head[1], head[2] + 0.45])
      if (!q) return
      ls.push({ i, x: q[0] - w / 2, y: q[1] - h - S(14), depth: q[2] })
    })
    // nearest first keeps its place, the others climb above it
    ls.sort((a, b) => a.depth - b.depth)
    for (let a = 0; a < ls.length; a++) {
      for (let b = 0; b < a; b++) {
        const A = ls[a]
        const B = ls[b]
        if (Math.abs(A.x - B.x) < w && Math.abs(A.y - B.y) < h + S(4)) A.y = B.y - h - S(6)
      }
    }
    for (const l of ls) {
      const col = this.colors[l.i]
      const pl = match.players[l.i]
      this.box(l.x, l.y, w, h)
      this.ctx.fillStyle = col
      this.ctx.fillRect(l.x, l.y, S(3), h)
      this.text((names[l.i] || `P${l.i + 1}`).slice(0, 12), l.x + S(10), l.y + S(5), S(16), this.TXT)
      if (o.show_energy) {
        const e = sampleAt(pl.energy, t)
        this.text(String(Math.round(e)), l.x + w - S(8), l.y + S(5), S(15), this.readable(col), 'bold', 'right')
        this.bar(l.x + S(10), l.y + h - S(9), w - S(18), S(4), e / 100, e < 25 ? OUT_COLOR : col)
      }
      // pointer
      const cx = l.x + w / 2
      const c = this.ctx
      c.fillStyle = col
      c.beginPath()
      c.moveTo(cx - S(7), l.y + h + S(4))
      c.lineTo(cx + S(7), l.y + h + S(4))
      c.lineTo(cx, l.y + h + S(12))
      c.closePath()
      c.fill()
      this.labelPos.set(l.i, [cx, l.y])
    }
  }

  // ------------------------------------------------------------ shuttle
  private shuttle() {
    const { frame, match, t } = this.inp
    const sh = frame.shuttle
    if (!sh || !sh.flying) return
    const S = this.S
    const pts: V2[] = []
    for (let k = 8; k >= 0; k--) {
      const s2 = k === 0 ? sh : shuttleAt(match, t - k / 30)
      if (!s2 || !s2.flying) continue
      const p = this.project(s2.pos)
      if (p) pts.push(p)
    }
    for (let k = 1; k < pts.length; k++) this.poly([pts[k - 1], pts[k]], this.SHUT, S(1 + (3 * k) / pts.length))
    const c = this.project(sh.pos)
    if (!c) return
    const r = S(20)
    const x = this.ctx
    x.strokeStyle = this.SHUT
    x.lineWidth = Math.max(1, S(2))
    x.beginPath()
    x.arc(c[0], c[1], r, 0, Math.PI * 2)
    x.stroke()
    x.fillStyle = '#ffffff'
    x.beginPath()
    x.arc(c[0], c[1], Math.max(2, S(3)), 0, Math.PI * 2)
    x.fill()
    const L = S(9)
    const rr = r + S(8)
    const rot = t * 2
    for (let k = 0; k < 4; k++) {
      const a = rot + (k * Math.PI) / 2
      this.poly(
        [
          [c[0] + rr * Math.cos(a), c[1] + rr * Math.sin(a)],
          [c[0] + (rr + L) * Math.cos(a), c[1] + (rr + L) * Math.sin(a)],
        ],
        this.SHUT,
        S(2.5),
      )
    }
    let label = this.s.lock_on
    const parts = [this.s.lock_on]
    if (this.o.show_shot_speed && sh.shot) parts.push(`${Math.round(liveSpeed(sh.shot, t))} km/h`)
    if (this.o.show_3d) parts.push(`${sh.pos[2].toFixed(1)} m`)
    label = parts.join('  ·  ')
    const tw = this.width(label, S(15), 'semi')
    let bx = c[0] + r + S(14)
    let by = c[1] - r - S(30)
    bx = Math.min(bx, VW - tw - S(20))
    by = Math.max(by, S(4))
    this.box(bx, by, tw + S(16), S(22), Math.min(1, this.alpha * 0.95))
    this.poly(
      [
        [bx, by + S(22)],
        [c[0] + r * 0.7, c[1] - r * 0.7],
      ],
      this.SHUT,
      1,
    )
    x.fillStyle = this.SHUT
    x.fillRect(bx, by, S(3), S(22))
    this.text(label, bx + S(9), by + S(3), S(15), '#ffffff', 'semi')
  }

  private shadow() {
    const { frame, t } = this.inp
    const sh = frame.shuttle
    if (!sh || !sh.flying || !sh.shot) return
    const S = this.S
    const v = frame.view
    const top = this.project(sh.pos)
    const foot = this.project([sh.pos[0], sh.pos[1], 0])
    if (top && foot) {
      this.ctx.setLineDash([S(4), S(5)])
      this.poly([top, foot], this.SHUT, S(1.5), false, 0.7)
      this.ctx.setLineDash([])
      const g = groundCircle(v, [sh.pos[0], sh.pos[1]], 0.12, 0.01, 16)
      this.poly(g, this.SHUT, S(2), true, 0.85)
    }
    // where this flight comes down
    const p1 = sh.shot.p1
    const ring = groundCircle(v, [p1[0], p1[1]], 0.3 + 0.05 * Math.sin(t * 8), 0.01, 32)
    this.ctx.setLineDash([S(6), S(5)])
    this.poly(ring, this.SHUT, S(2), true, 0.85)
    this.ctx.setLineDash([])
    const q = this.project([p1[0], p1[1], 0])
    if (q) {
      const L = S(8)
      this.poly(
        [
          [q[0] - L, q[1]],
          [q[0] + L, q[1]],
        ],
        this.SHUT,
        S(2),
      )
      this.poly(
        [
          [q[0], q[1] - L],
          [q[0], q[1] + L],
        ],
        this.SHUT,
        S(2),
      )
    }
  }

  // ------------------------------------------------------------ events
  private popups() {
    const { match, t, frame } = this.inp
    const S = this.S
    const r = rallyAt(match, t)
    if (!r) return
    for (const sh of r.shots) {
      if (!(t >= sh.t0 && t < sh.t0 + 1)) continue
      const age = t - sh.t0
      const a = age < 0.7 ? 1 : Math.max(0, (1 - age) / 0.3)
      let anchor = this.labelPos.get(sh.hitter)
      if (!anchor) {
        const q = frame.view.project(frame.poses[sh.hitter].joints[0])
        if (!q) continue
        anchor = [q[0], q[1] - S(40)]
      }
      const big = KIND[sh.type] === 'smash'
      const size = S(big ? 34 : 26) + S(6) * (1 - Math.min(1, age * 4))
      const txt = shotLabel(sh.type, this.o.lang) + (big ? '!' : '')
      const y = anchor[1] - S(8) - age * S(18)
      const col = this.colors[sh.hitter]
      this.text(txt, anchor[0] + S(2), y + S(2), size, '#000000', 'bold', 'center', 'bottom', a * 0.6)
      this.text(txt, anchor[0], y, size, col, 'bold', 'center', 'bottom', a)
      // speed off the racket, on every shot
      if (this.o.show_shot_speed) {
        this.text(
          `${Math.round(sh.speed)} km/h`,
          anchor[0],
          y - size - S(2),
          S(19),
          '#ffffff',
          'bold',
          'center',
          'bottom',
          a,
        )
      }
    }
  }

  private landing() {
    const { match, t, frame } = this.inp
    const S = this.S
    for (const r of match.rallies) {
      if (!(t >= r.end && t < r.end + 1.8)) continue
      const age = (t - r.end) / 1.8
      const good = r.ending === 'winner'
      const col = good ? IN_COLOR : OUT_COLOR
      const c: V2 = [r.landing[0], r.landing[1]]
      const pulse = 1 + 0.25 * Math.sin(age * Math.PI * 6)
      for (const [rad, th] of [
        [0.45 * pulse, 2.5],
        [0.28, 1.5],
      ]) {
        const d: V2[] = []
        for (let k = 0; k < 4; k++) {
          const p = this.project([
            c[0] + rad * Math.cos((k * Math.PI) / 2),
            c[1] + rad * Math.sin((k * Math.PI) / 2),
            0.01,
          ])
          if (p) d.push(p)
        }
        this.poly(d, col, S(th), true)
      }
      this.poly(groundCircle(frame.view, c, 0.7, 0.01, 40), col, S(1.2), true)
      const p = this.project([c[0], c[1], 0])
      if (!p) continue
      const label = good ? this.s.in : r.ending === 'net' ? this.s.net_short : this.s.out_short
      const tw = this.width(label, S(18))
      const bx = p[0] - tw / 2 - S(8)
      const by = p[1] - S(56)
      this.box(bx, by, tw + S(16), S(26))
      this.ctx.strokeStyle = col
      this.ctx.lineWidth = 1
      this.ctx.strokeRect(bx, by, tw + S(16), S(26))
      this.text(label, p[0], by + S(4), S(18), col, 'bold', 'center')
    }
  }

  private banner() {
    const { match, t, teams } = this.inp
    const S = this.S
    for (const r of match.rallies) {
      if (!(t >= r.end && t < r.end + 2.6)) continue
      const age = (t - r.end) / 2.6
      const a = age < 0.8 ? 1 : Math.max(0, (1 - age) / 0.2)
      const col = this.teamColor(r.winner)
      const why = this.o.show_reason ? reasonOf(r, this.o.lang) : this.s[r.ending]
      const sub = `${why}   ·   ${r.scoreAfter[0]} - ${r.scoreAfter[1]}`
      const w = Math.min(VW * 0.9, Math.max(S(560), this.width(sub, S(18), 'semi') + S(56)))
      const h = S(104)
      const x = (VW - w) / 2
      const y = VH * 0.14
      this.ctx.globalAlpha = a
      this.box(x, y, w, h, Math.min(1, this.alpha + 0.05))
      this.ctx.fillStyle = col
      if (this.o.theme === 'broadcast') {
        this.ctx.beginPath()
        this.ctx.roundRect(x, y, w, S(8), [S(8), S(8), 0, 0])
        this.ctx.fill()
      } else this.ctx.fillRect(x, y, w, S(4))
      this.ctx.globalAlpha = 1
      this.text(`${this.s.point} · ${teams[r.winner]}`, VW / 2, y + S(12), S(36), col, 'bold', 'center', 'top', a)
      this.text(sub, VW / 2, y + h - S(12), S(18), '#ffffff', 'semi', 'center', 'bottom', a)
    }
  }

  // ------------------------------------------------------------ panels
  private layout() {
    const o = this.o
    const S = this.S
    const M = S(20)
    // stacks: each corner fills from its edge
    const cur: Record<'TL' | 'TR' | 'BL' | 'BR', number> = { TL: M, TR: M, BL: VH - M, BR: VH - M }
    const place = (corner: 'TL' | 'TR' | 'BL' | 'BR', w: number, h: number): Box => {
      const x = corner[1] === 'L' ? M : VW - M - w
      let y: number
      if (corner[0] === 'T') {
        y = cur[corner]
        cur[corner] += h + S(10)
      } else {
        y = cur[corner] - h
        cur[corner] -= h + S(10)
      }
      return [x, y, w, h]
    }
    // top bar
    const panels: ((x: number, y: number, w: number, h: number) => void)[] = []
    if (o.show_topbar) {
      if (o.show_rally_time) panels.push((x, y, w, h) => this.topTime(x, y, w, h))
      if (o.show_shot_count) panels.push((x, y, w, h) => this.topShots(x, y, w, h))
      if (o.show_shuttle_panel) panels.push((x, y, w, h) => this.topShuttle(x, y, w, h))
      if (o.show_score) panels.push((x, y, w, h) => this.topScore(x, y, w, h))
    }
    const pw = S(210)
    const ph = S(62)
    const gap = S(10)
    if (panels.length) {
      const total = panels.length * pw + (panels.length - 1) * gap
      const x0 = o.topbar_pos === 'center' ? (VW - total) / 2 : M
      panels.forEach((fn, k) => fn(x0 + k * (pw + gap), M, pw, ph))
      if (o.topbar_pos === 'left') cur.TL = M + ph + S(10)
    }
    // club badge
    const name = (o.club_name || '').trim()
    if (name || this.inp.logo) {
      const lh = S(40)
      const logoW = this.inp.logo ? (lh * this.inp.logo.naturalWidth) / Math.max(1, this.inp.logo.naturalHeight) : 0
      const w = S(20) + (logoW ? logoW + (name ? S(10) : 0) : 0) + (name ? this.width(name, S(22)) : 0)
      const [x, y, bw, bh] = place(o.logo_pos, w, S(56))
      this.box(x, y, bw, bh)
      let cx = x + S(10)
      if (this.inp.logo && logoW) {
        this.ctx.drawImage(this.inp.logo, cx, y + (bh - lh) / 2, logoW, lh)
        cx += logoW + S(10)
      }
      if (name) this.text(name, cx, y + bh / 2, S(22), this.TXT, 'bold', 'left', 'middle')
    }
    if (o.show_map) {
      const corner = o.map_pos === 'auto' ? 'TR' : o.map_pos
      const [x, y, w, h] = place(corner, S(420), o.show_formation ? S(262) : S(236))
      this.map(x, y, w, h)
    }
    if (o.show_cards) {
      const n = this.inp.match.players.length
      const ch = o.show_card_stats ? S(62) : S(40)
      const corner = o.cards_pos === 'auto' ? 'TL' : o.cards_pos
      const [x, y, w] = place(corner, S(340), n * ch + (n - 1) * S(6))
      for (let i = 0; i < n; i++) this.card(i, x, y + i * (ch + S(6)), w, ch)
    }
    // smash radar: bottom right, above whatever already sits in that corner
    if (o.show_events && o.show_smash_radar) {
      const hit = this.radarSmash()
      if (hit) {
        const [x, y, w, h] = place('BR', S(250), S(96))
        this.smashRadar(x, y, w, h, hit)
      }
    }
  }

  /** the smash the radar shows: the last one hit, for 2 s (as the backend: hud.radar_smash) */
  private radarSmash() {
    const { match, t } = this.inp
    let last: { t0: number; speed: number; hitter: number } | null = null
    const all: { t0: number; speed: number; hitter: number }[] = []
    for (const r of match.rallies) for (const sh of r.shots) if (KIND[sh.type] === 'smash' && sh.t0 <= t) all.push(sh)
    for (const sh of all) if (!last || sh.t0 > last.t0) last = sh
    if (!last || t - last.t0 >= RADAR_S) return null
    const record = all.length > 1 && all.every((sh) => sh.speed <= last!.speed)
    return { ...last, record, age: t - last.t0 }
  }

  private smashRadar(
    x: number,
    y: number,
    w: number,
    h: number,
    hit: { speed: number; hitter: number; record: boolean; age: number },
  ) {
    const S = this.S
    const ctx = this.ctx
    ctx.save()
    ctx.globalAlpha = Math.max(0, Math.min(1, hit.age / 0.12, (RADAR_S - hit.age) / 0.4))
    this.panel(x, y, w, h, this.s.smash_radar, this.SHUT)
    const txt = String(Math.round(hit.speed))
    this.text(txt, x + S(12), y + h - S(24), S(44), this.TXT, 'bold', 'left', 'bottom')
    this.text('km/h', x + S(18) + this.width(txt, S(44)), y + h - S(30), S(16), this.MUTED, 'semi', 'left', 'bottom')
    const name = this.fit(this.inp.names[hit.hitter] ?? '', w * 0.4, S(16), 'bold')
    this.text(
      name,
      x + w - S(12),
      y + h - S(30),
      S(16),
      this.readable(this.colors[hit.hitter]),
      'bold',
      'right',
      'bottom',
    )
    if (hit.record) this.text(this.s.record, x + w - S(12), y + S(8), S(12), this.SHUT, 'bold', 'right', 'top')
    this.bar(x + S(12), y + h - S(17), w - S(24), S(7), hit.speed / 400, this.SHUT, 24)
    ctx.restore()
  }

  private value(x: number, y: number, ph: number, txt: string, color = this.TXT) {
    const S = this.S
    this.text(txt, x + S(12), y + ph - S(6), S(30), color, 'bold', 'left', 'bottom')
    return this.width(txt, S(30))
  }

  private topTime(x: number, y: number, w: number, h: number) {
    const { match, t } = this.inp
    this.panel(x, y, w, h, this.s.rally_time)
    const r = rallyAt(match, t)
    let d = 0
    let live = false
    if (r && t >= r.serve) {
      d = Math.min(t, r.end) - r.serve
      live = t < r.end
    }
    const m = Math.floor(d / 60)
    const s = d - m * 60
    this.value(x, y, h, `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`, live ? this.TXT : this.DIM)
  }

  private topShots(x: number, y: number, w: number, h: number) {
    const { match, t } = this.inp
    const S = this.S
    this.panel(x, y, w, h, this.s.rally)
    const r = rallyAt(match, t)
    const n = r ? r.shots.filter((s) => s.t0 <= t).length : 0
    const tw = this.value(x, y, h, String(n))
    this.text(this.s.shots, x + S(20) + tw, y + h - S(12), S(15), this.MUTED, 'semi', 'left', 'bottom')
  }

  private topShuttle(x: number, y: number, w: number, h: number) {
    const { match, t } = this.inp
    const S = this.S
    this.panel(x, y, w, h, this.s.shuttle, this.SHUT)
    const sh = lastShotAt(match, t)
    if (sh) {
      const col = this.readable(this.colors[sh.hitter])
      const lab = shotLabel(sh.type, this.o.lang)
      if (!this.o.show_shot_speed) {
        this.value(x, y, h, lab, col)
        return
      }
      const tw = this.value(x, y, h, String(Math.round(sh.speed)))
      this.text('km/h', x + S(18) + tw, y + h - S(12), S(15), this.MUTED, 'semi', 'left', 'bottom')
      this.text(lab, x + w - S(10), y + h - S(12), S(15), col, 'semi', 'right', 'bottom')
    } else {
      this.value(x, y, h, '---', this.DIM)
      this.text(this.s.searching, x + w - S(10), y + h - S(12), S(13), this.DIM, 'semi', 'right', 'bottom')
    }
  }

  private topScore(x: number, y: number, w: number, h: number) {
    const { match, t, teams } = this.inp
    const S = this.S
    this.panel(x, y, w, h, this.s.score)
    const [a, b] = scoreAt(match, t)
    const ca = this.readable(this.teamColor(0))
    const cb = this.readable(this.teamColor(1))
    const mid = x + w / 2
    this.text(String(a), mid - S(16), y + h - S(4), S(34), ca, 'bold', 'right', 'bottom')
    this.text('-', mid, y + h - S(8), S(24), this.MUTED, 'bold', 'center', 'bottom')
    this.text(String(b), mid + S(16), y + h - S(4), S(34), cb, 'bold', 'left', 'bottom')
    // team names in the space left beside the numbers
    const room = (n: number) => w / 2 - S(16) - this.width(String(n), S(34)) - S(18)
    this.text(this.fit(teams[0], room(a), S(12)), x + S(10), y + h - S(10), S(12), ca, 'semi', 'left', 'bottom')
    this.text(this.fit(teams[1], room(b), S(12)), x + w - S(10), y + h - S(10), S(12), cb, 'semi', 'right', 'bottom')
  }

  private card(i: number, x: number, y: number, w: number, h: number) {
    const { match, t, names } = this.inp
    const S = this.S
    const o = this.o
    const pl = match.players[i]
    const col = this.colors[i]
    this.box(x, y, w, h)
    this.ctx.fillStyle = col
    this.ctx.fillRect(x, y, S(4), h)
    const e = sampleAt(pl.energy, t)
    this.text((names[i] || `P${i + 1}`).slice(0, 14), x + S(14), y + S(7), S(18), this.readable(col))
    if (o.show_energy) {
      const ev = String(Math.round(e))
      this.text(ev, x + w - S(10), y + S(7), S(18), this.TXT, 'bold', 'right')
      this.text(this.s.energy, x + w - S(16) - this.width(ev, S(18)), y + S(10), S(12), this.MUTED, 'semi', 'right')
      this.bar(x + S(14), y + S(30), w - S(24), S(4), e / 100, e < 25 ? OUT_COLOR : col)
    }
    if (o.show_card_stats) {
      const v = sampleAt(pl.speed, t)
      const yy = y + h - S(20)
      this.text(this.s.move, x + S(14), yy, S(12), this.MUTED, 'semi')
      this.bar(x + S(62), yy + S(2), S(120), S(8), v / 5, col, 8)
      this.text(`${(v * 3.6).toFixed(1)} km/h`, x + w - S(70), yy - S(1), S(14), this.TXT, 'semi', 'right')
      this.text(`${Math.round(sampleAt(pl.dist, t))} m`, x + w - S(10), yy - S(1), S(14), this.TXT, 'semi', 'right')
    }
  }

  /** Rally path on the map, as in the video HUD: a numbered dot where each shot of the
   * point was played, an arrow drawn along the shot in flight, then only a very thin
   * translucent line. Starts again at each point (kept 3 s after it, then fades). */
  private rallyPath(m: (x: number, y: number) => V2, t: number) {
    const r = this.inp.match.rallies.find((q) => q.shots.length && t >= q.shots[0].t0 && t < q.end + 3)
    if (!r) return
    const S = this.S
    const c = this.ctx
    const fade = Math.min(1, (r.end + 3 - t) / 0.5)
    const shots = r.shots.filter((sh) => sh.t0 <= t)
    const line = (a: V2, b: V2) => {
      c.beginPath()
      c.moveTo(a[0], a[1])
      c.lineTo(b[0], b[1])
      c.stroke()
    }
    c.save()
    c.lineCap = 'round'
    // shots over: thin translucent lines
    c.globalAlpha = 0.5 * fade
    c.strokeStyle = this.TXT
    c.lineWidth = Math.max(1, S(1.1))
    for (const sh of shots) if (t >= sh.t1) line(m(sh.p0[0], sh.p0[1]), m(sh.p1[0], sh.p1[1]))
    // shot in flight: the arrow grows with it
    c.globalAlpha = fade
    const cur = shots.find((sh) => t < sh.t1)
    if (cur) {
      const a = m(cur.p0[0], cur.p0[1])
      const b = m(cur.p1[0], cur.p1[1])
      const f = Math.min(1, Math.max(0, (t - cur.t0) / Math.max(1e-3, cur.t1 - cur.t0)))
      const tip: V2 = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
      const n = Math.hypot(tip[0] - a[0], tip[1] - a[1])
      if (n > 1) {
        const ux = (tip[0] - a[0]) / n
        const uy = (tip[1] - a[1]) / n
        const L = Math.min(S(10), n)
        const base: V2 = [tip[0] - ux * L * 0.8, tip[1] - uy * L * 0.8]
        c.strokeStyle = this.BG
        c.lineWidth = S(4.5)
        line(a, base)
        c.strokeStyle = this.SHUT
        c.lineWidth = S(2.5)
        line(a, base)
        c.beginPath()
        c.moveTo(tip[0] + ux * S(1), tip[1] + uy * S(1))
        c.lineTo(tip[0] - ux * L - uy * L * 0.55, tip[1] - uy * L + ux * L * 0.55)
        c.lineTo(tip[0] - ux * L + uy * L * 0.55, tip[1] - uy * L - ux * L * 0.55)
        c.closePath()
        c.fillStyle = this.SHUT
        c.fill()
        c.strokeStyle = this.BG
        c.lineWidth = Math.max(1, S(1))
        c.stroke()
      }
    }
    // numbered dots, in the hitter's colour
    shots.forEach((sh, k) => {
      const [px, py] = m(sh.p0[0], sh.p0[1])
      const col = this.colors[sh.hitter] ?? this.teamColor(sh.side)
      const grow = Math.min(1, 0.5 + (t - sh.t0) / 0.15)
      const rr = Math.max(2, S(8) * grow)
      c.globalAlpha = fade
      c.fillStyle = this.BG
      c.beginPath()
      c.arc(px, py, rr + S(1.5), 0, Math.PI * 2)
      c.fill()
      c.fillStyle = col
      c.beginPath()
      c.arc(px, py, rr, 0, Math.PI * 2)
      c.fill()
      if (grow >= 0.99) {
        const ink = contrast(col, '#141014') >= contrast(col, '#fafafa') ? '#141014' : '#fafafa'
        this.text(String(k + 1), px, py + S(0.5), k < 9 ? S(11) : S(9.5), ink, 'bold', 'center', 'middle', fade)
      }
    })
    c.restore()
  }

  private map(x: number, y: number, w: number, h: number) {
    const { match, t, frame, names, teams } = this.inp
    const S = this.S
    const o = this.o
    this.panel(x, y, w, h, this.s.court_map)
    this.text(this.s.positions, x + w - S(12), y + S(9), S(12), this.MUTED, 'semi', 'right')
    const pad = S(24)
    const top = y + S(36)
    const bottom = o.show_formation ? y + h - S(34) : y + h - S(14)
    const cw = w - pad * 2
    const chh = bottom - top
    const k = Math.min(cw / COURT.L, chh / COURT.W)
    const ox = x + (w - COURT.L * k) / 2
    const oy = top + (chh - COURT.W * k) / 2
    const m = (cx: number, cy: number): V2 => [ox + cx * k, oy + (COURT.W - cy) * k]
    const c = this.ctx
    c.fillStyle = rgba('#1d6b45', 0.9)
    c.fillRect(ox, oy, COURT.L * k, COURT.W * k)
    c.strokeStyle = 'rgba(255,255,255,0.75)'
    c.lineWidth = 1
    const ln = (a: V2, b: V2) => {
      c.beginPath()
      c.moveTo(a[0], a[1])
      c.lineTo(b[0], b[1])
      c.stroke()
    }
    const { L, W, NET, SHORT, LONG_D, SINGLES } = COURT
    for (const yy of [0, SINGLES, W - SINGLES, W]) ln(m(0, yy), m(L, yy))
    for (const xx of [0, LONG_D, NET - SHORT, NET + SHORT, L - LONG_D, L]) ln(m(xx, 0), m(xx, W))
    ln(m(0, W / 2), m(NET - SHORT, W / 2))
    ln(m(NET + SHORT, W / 2), m(L, W / 2))
    c.strokeStyle = '#ffffff'
    c.lineWidth = S(3)
    c.setLineDash([S(6), S(5)])
    ln(m(NET, -0.2), m(NET, W + 0.2))
    c.setLineDash([])
    if (o.show_rally_path) this.rallyPath(m, t)
    // trails + players
    match.players.forEach((pl, i) => {
      const col = this.colors[i]
      const pts: V2[] = []
      for (let s = 20; s >= 0; s--) {
        const p = playerPos(pl, t - s * 0.08)
        pts.push(m(p[0], p[1]))
      }
      this.poly(pts, col, S(2), false, 0.6)
      const [px, py] = m(...playerPos(pl, t))
      c.fillStyle = col
      c.strokeStyle = '#ffffff'
      c.lineWidth = S(2)
      c.beginPath()
      c.arc(px, py, S(7), 0, Math.PI * 2)
      c.fill()
      c.stroke()
      this.text((names[i] || `P${i + 1}`).slice(0, 8), px, py - S(10), S(12), '#ffffff', 'semi', 'center', 'bottom')
    })
    const sh = frame.shuttle
    if (sh && sh.flying) {
      const [sx, sy] = m(sh.pos[0], sh.pos[1])
      c.fillStyle = this.SHUT
      c.beginPath()
      c.arc(sx, sy, S(4), 0, Math.PI * 2)
      c.fill()
    }
    if (o.show_formation && match.mode === 'doubles') {
      for (const side of [0, 1] as const) {
        const f = this.s[formation(match, side, t)]
        const col = this.readable(this.teamColor(side))
        const txt = `${teams[side].slice(0, 10)}  ·  ${f}`
        this.text(
          txt,
          side === 0 ? x + S(12) : x + w - S(12),
          y + h - S(10),
          S(12),
          col,
          'semi',
          side === 0 ? 'left' : 'right',
          'bottom',
        )
      }
    }
  }
}

// ------------------------------------------------------------ demo step overlays
/** step "court": the 4 corners and the 3D net check, as in the setup wizard */
export function drawCourtOverlay(ctx: CanvasRenderingContext2D, frame: Frame, offset: V2[], accent = '#4fd8ff') {
  const v = frame.view
  const { L, W, NET } = COURT
  const world: V3[] = [
    [0, 0, 0],
    [L, 0, 0],
    [L, W, 0],
    [0, W, 0],
  ]
  const pts = world.map((p, k) => {
    const q = v.project(p)!
    return [q[0] + (offset[k]?.[0] ?? 0), q[1] + (offset[k]?.[1] ?? 0)] as V2
  })
  ctx.strokeStyle = accent
  ctx.lineWidth = 2
  ctx.beginPath()
  pts.forEach((p, k) => (k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])))
  ctx.closePath()
  ctx.stroke()
  ctx.fillStyle = rgba(accent, 0.08)
  ctx.fill()
  // net in 3D, dashed
  const a = v.project([NET, 0, 1.55])
  const b = v.project([NET, W, 1.55])
  if (a && b) {
    ctx.setLineDash([8, 6])
    ctx.strokeStyle = '#4f8bff'
    ctx.lineWidth = 2.5
    ctx.beginPath()
    ctx.moveTo(a[0], a[1])
    ctx.lineTo(b[0], b[1])
    ctx.stroke()
    ctx.setLineDash([])
  }
  pts.forEach((p, k) => {
    ctx.fillStyle = '#0a121a'
    ctx.strokeStyle = accent
    ctx.lineWidth = 2.5
    ctx.beginPath()
    ctx.arc(p[0], p[1], 17, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = '#ffffff'
    ctx.font = `700 18px ${FONT}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(String(k + 1), p[0], p[1] + 1)
  })
}

/** step "players": detection boxes and skeletons, like YOLO-pose output */
export function drawDetections(ctx: CanvasRenderingContext2D, frame: Frame, names: string[], colors: string[]) {
  const v = frame.view
  frame.poses.forEach((pose, i) => {
    const b = playerBox(v, pose)
    if (!b) return
    const col = colors[i]
    ctx.strokeStyle = col
    ctx.lineWidth = 2
    ctx.strokeRect(b[0], b[1], b[2], b[3])
    const P = pose.joints.map((j) => v.project(j))
    ctx.lineWidth = 2
    for (const [a, c] of BONES) {
      const pa = P[a]
      const pc = P[c]
      if (!pa || !pc) continue
      ctx.beginPath()
      ctx.moveTo(pa[0], pa[1])
      ctx.lineTo(pc[0], pc[1])
      ctx.stroke()
    }
    const label = `${names[i] || `P${i + 1}`} · ${(0.86 + ((i * 37) % 11) / 100).toFixed(2)}`
    ctx.font = `700 13px ${FONT}`
    const tw = ctx.measureText(label).width
    ctx.fillStyle = col
    ctx.fillRect(b[0] - 1, b[1] - 20, tw + 12, 20)
    ctx.fillStyle = lum(col) > 0.4 ? '#0a1018' : '#ffffff'
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, b[0] + 5, b[1] - 10)
  })
}
