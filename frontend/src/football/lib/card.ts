/**
 * A player's card to share (1080 x 1350, the portrait size of phones): name, team, key numbers and the heatmap.
 * Always drawn light, so it reads the same wherever it is sent.
 */
import { i18n } from '../../i18n'
import type { PlayerStats } from './api'
import { num } from './format'
import { topView } from './pitch'
import { LIGHT, rampColour } from './theme'

export interface CardData {
  player: PlayerStats
  teamName: string
  teamColour: string
  matchName: string
  matchDate: string | null
  pitch: { length_m: number; width_m: number; goal_width_m?: number } | null
}

export function playerCard({ player, teamName, teamColour, matchName, matchDate, pitch }: CardData): HTMLCanvasElement {
  const W = 1080
  const H = 1350
  const look = LIGHT
  const t = (key: string, named?: Record<string, unknown>) => i18n.global.t(`football.card.${key}`, named ?? {})
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')!
  const font = (weight: number, size: number) =>
    `${weight} ${size}px Bahnschrift, "DIN Alternate", "Segoe UI", system-ui, -apple-system, sans-serif`
  ctx.fillStyle = look.surface
  ctx.fillRect(0, 0, W, H)
  // header band, in NitoMatch's colours
  ctx.fillStyle = '#0e1822'
  ctx.fillRect(0, 0, W, 150)
  ctx.fillStyle = '#4fd8ff'
  ctx.fillRect(0, 146, W, 4)
  ctx.fillStyle = '#ffffff'
  ctx.font = font(700, 44)
  ctx.fillText('NITO', 64, 92)
  ctx.fillStyle = '#4fd8ff'
  ctx.fillText('MATCH', 64 + ctx.measureText('NITO').width, 92)
  ctx.fillStyle = '#ffffff'
  ctx.font = font(500, 30)
  ctx.textAlign = 'right'
  ctx.fillText([matchName, matchDate].filter(Boolean).join(' · ').slice(0, 40), W - 64, 92)
  ctx.textAlign = 'left'
  // name and team
  const keeper = player.role === 'goalkeeper'
  ctx.fillStyle = look.ink
  ctx.font = font(700, 92)
  ctx.fillText((player.name || (player.number != null ? `#${player.number}` : player.id)).slice(0, 16), 64, 270)
  ctx.fillStyle = teamColour
  ctx.beginPath()
  ctx.arc(80, 320, 14, 0, 2 * Math.PI)
  ctx.fill()
  ctx.fillStyle = look.ink2
  ctx.font = font(500, 36)
  ctx.fillText(`${teamName}${keeper ? ` · ${t('goalkeeper')}` : ''}`, 108, 333)
  // the key numbers: running, then with the ball once the actions are computed (a second row)
  const s = player.stats
  const tiles: [string, string][] = [
    [t('distance'), `${num(s.distance_m, 0)} m`],
    [t('topSpeed'), `${num(s.top_speed_kmh, 1)} km/h`],
    [t('sprints'), `${num(s.sprints, 0)}`],
  ]
  const ball = s.passes != null
  if (ball) {
    tiles.push(
      keeper ? [t('saves'), `${num(s.saves, 0)}`] : [t('goals'), `${num(s.goals, 0)}`],
      [t('passes'), `${num(s.passes_completed, 0)}/${num(s.passes, 0)}`],
      keeper
        ? [t('conceded'), `${num(s.goals_conceded, 0)}`]
        : [t('shots'), `${num(s.shots, 0)} (${num(s.shots_on_target, 0)})`],
    )
  }
  const tileH = ball ? 140 : 190
  tiles.forEach(([label, value], k) => {
    const x = 64 + (k % 3) * 330
    const y = 380 + Math.floor(k / 3) * (tileH + 16)
    ctx.fillStyle = look.page
    roundRect(ctx, x, y, 300, tileH, 12)
    ctx.fillStyle = look.ink2
    ctx.font = font(500, ball ? 28 : 30)
    ctx.fillText(label, x + 28, y + (ball ? 48 : 58))
    ctx.fillStyle = look.ink
    ctx.font = font(700, ball ? 54 : 64)
    ctx.fillText(value, x + 28, y + (ball ? 112 : 145))
  })
  const below = ball ? 380 + 2 * (tileH + 16) + 34 : 650
  ctx.fillStyle = look.ink2
  ctx.font = font(500, 32)
  ctx.fillText(
    t('fast', { m: num(s.high_intensity_distance_m, 0) }) +
      '   ·   ' +
      t('seen', { min: Math.round((s.time_seen_s || 0) / 60) }) +
      (s.time_in_goal_s ? '   ·   ' + t('inGoal', { min: Math.round(s.time_in_goal_s / 60) }) : ''),
    64,
    below,
  )
  // heatmap
  if (pitch && player.heatmap?.share) {
    const wide = ball ? W - 200 : W - 128
    const view = topView({ length: pitch.length_m, width: pitch.width_m, goal: pitch.goal_width_m, widthPx: wide })
    const y0 = below + 40
    ctx.save()
    ctx.translate((W - wide) / 2, y0)
    view.drawPitch(ctx, { grass: look.page, lines: look.page, camera: false })
    const grid = player.heatmap.share
    const top = Math.max(1e-9, ...grid.flat())
    grid.forEach((row, j) =>
      row.forEach((v, i) => {
        if (v <= 0) return
        const [x0, y1] = view.px(i, j)
        const [x1, y2] = view.px(i + 1, j + 1)
        ctx.fillStyle = rampColour(look, v / top)
        ctx.fillRect(Math.min(x0, x1) + 1, Math.min(y1, y2) + 1, Math.abs(x1 - x0) - 2, Math.abs(y2 - y1) - 2)
      }),
    )
    view.drawPitch(ctx, { fill: false, lines: look.ink2, camera: false })
    ctx.restore()
    ctx.fillStyle = look.muted
    ctx.font = font(500, 26)
    ctx.fillText(t('heatmap'), 64, y0 + view.height + 44)
  }
  ctx.fillStyle = look.muted
  ctx.font = font(500, 24)
  ctx.textAlign = 'right'
  ctx.fillText(t('footer'), W - 64, H - 40)
  return canvas
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.fill()
}
