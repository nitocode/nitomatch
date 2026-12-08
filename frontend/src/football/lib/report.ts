/**
 * The match report: its sections, ready-made templates, and the ways out (a standalone web page, a PDF through
 * printing, images in a .zip, JSON, CSV tables). The report is drawn in the page (the Export tab's preview),
 * always on white with the light chart colours; the exports are made from that drawing, so what you see is what
 * you get.
 */
import { i18n } from '../../i18n'
import type { MatchDocument, MatchEvent, PlayerStats } from './api'
import { canvasToBlob, svgToBlob } from '../../lib/exporting'
import { METRICS, clock, metricLabel, num, withUnit } from './format'
import { zip, type ZipEntry } from '../../lib/zip'

const t = (key: string) => i18n.global.t(key)

/** The parts of a report; label and text: `football.report.section.<id>.label` / `.text`. */
export const SECTIONS: { id: string; ball?: boolean }[] = [
  { id: 'header' },
  { id: 'summary', ball: true },
  { id: 'timeline', ball: true },
  { id: 'goals', ball: true },
  { id: 'teams' },
  { id: 'ranking' },
  { id: 'zones' },
  { id: 'passmap', ball: true },
  { id: 'heatmaps' },
  { id: 'cards' },
  { id: 'table' },
  { id: 'actions', ball: true },
  { id: 'method' },
]

/** The ways out; label and text: `football.report.format.<id>.label` / `.text`. */
export const FORMATS = ['html', 'pdf', 'images', 'json', 'csv'] as const
export type ReportFormat = (typeof FORMATS)[number]

export interface Template {
  /** the owner's name for it, or for a built-in one its id (shown as `football.report.template.<id>`) */
  name: string
  builtin?: boolean
  format: string
  sections: string[]
  metrics: string[]
  who?: string
}

/** ready-made templates; the owner's own ones are kept by the server (data/football/export-templates.json) */
export const TEMPLATES: Template[] = [
  {
    name: 'full',
    builtin: true,
    format: 'html',
    sections: [
      'header',
      'summary',
      'timeline',
      'goals',
      'teams',
      'ranking',
      'zones',
      'passmap',
      'heatmaps',
      'table',
      'method',
    ],
    metrics: ['distance_m', 'top_speed_kmh', 'passes_completed', 'shots'],
  },
  {
    name: 'share',
    builtin: true,
    format: 'images',
    sections: ['header', 'summary', 'goals', 'teams', 'cards'],
    metrics: ['distance_m'],
  },
  {
    name: 'players',
    builtin: true,
    format: 'images',
    sections: ['header', 'cards', 'heatmaps', 'table'],
    metrics: ['distance_m'],
  },
  {
    name: 'coach',
    builtin: true,
    format: 'pdf',
    sections: ['header', 'summary', 'timeline', 'passmap', 'zones', 'ranking', 'heatmaps', 'table', 'actions'],
    metrics: ['passes_completed', 'interceptions', 'distance_m', 'high_intensity_distance_m'],
  },
  { name: 'data', builtin: true, format: 'json', sections: ['header', 'table', 'actions', 'method'], metrics: [] },
]

export const templateLabel = (tpl: Template): string =>
  tpl.builtin ? t(`football.report.template.${tpl.name}`) : tpl.name

/** the report's look, for the preview and the files: one source */
export const REPORT_CSS = `
.report { background: #ffffff; color: #0b0b0b; font-family: Bahnschrift, "DIN Alternate", "Segoe UI", system-ui, -apple-system, sans-serif;
  line-height: 1.45; padding: 28px; max-width: 920px; margin: 0 auto; box-sizing: border-box; }
.report * { box-sizing: border-box; }
.report h1, .report h2, .report h3 { margin: 0; letter-spacing: 0.01em; }
.report p { margin: 0; }
.r-head { background: linear-gradient(150deg, #0a121a, #13314a); color: #ffffff; border-radius: 8px; padding: 22px 24px;
  display: grid; gap: 6px; border-left: 4px solid #4fd8ff; }
.r-brand { font-size: 12px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #4fd8ff; }
.r-head h1 { font-size: 28px; font-weight: 700; }
.r-head .r-sub { color: #c9d8e6; font-size: 14px; }
.r-score { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; margin-top: 8px; font-size: 18px; font-weight: 600; }
.r-score b { font-size: 34px; font-weight: 700; }
.r-note { font-size: 12px; color: #8ea3b7; }
.r-section { margin-top: 26px; display: grid; gap: 10px; break-inside: avoid; page-break-inside: avoid; }
.r-section > h2 { font-size: 18px; font-weight: 700; padding-bottom: 6px; border-bottom: 2px solid #e1e0d9; }
.r-section > .r-intro { color: #52514e; font-size: 13px; }
.r-grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); }
.r-grid.two { grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); }
.r-figure { display: grid; gap: 6px; margin: 0; }
.r-figure figcaption { font-size: 13px; font-weight: 600; }
.r-tile { border: 1px solid #e1e0d9; border-radius: 8px; padding: 12px 14px; display: grid; gap: 8px; }
.r-tile h3 { font-size: 15px; display: flex; align-items: center; gap: 8px; }
.r-kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.r-kpis div { display: grid; gap: 1px; }
.r-kpis small { color: #52514e; font-size: 12px; }
.r-kpis b { font-size: 19px; font-weight: 700; }
.r-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.r-table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
.r-table th, .r-table td { text-align: left; padding: 6px 6px; border-bottom: 1px solid #e1e0d9; white-space: nowrap; }
.r-table th { color: #52514e; font-weight: 600; font-size: 11.5px; }
.r-table td.n, .r-table th.n { text-align: right; font-variant-numeric: tabular-nums; }
.r-wrap { overflow-x: auto; }
.r-cards { display: grid; gap: 12px; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); }
.r-cards img { width: 100%; height: auto; border-radius: 8px; border: 1px solid #e1e0d9; }
.report svg { width: 100%; height: auto; display: block; }
.report canvas, .report img { max-width: 100%; height: auto; display: block; }
.r-method { color: #52514e; font-size: 13px; display: grid; gap: 6px; }
.r-foot { margin-top: 30px; padding-top: 12px; border-top: 1px solid #e1e0d9; color: #898781; font-size: 12px;
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.r-empty { color: #898781; font-size: 13px; }
@media print { .report { padding: 0; max-width: none; } .r-head { -webkit-print-color-adjust: exact; print-color-adjust: exact; } }
@media (max-width: 520px) { .report { padding: 14px; } .r-head h1 { font-size: 22px; } .r-kpis b { font-size: 16px; } }
`

export const slug = (text: string | null | undefined): string =>
  (text || 'match')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '') || 'match'

/** A copy of the drawn report that stands on its own: canvases become images, nothing interactive left. */
function standalone(root: HTMLElement): HTMLElement {
  const copy = root.cloneNode(true) as HTMLElement
  const live = root.querySelectorAll('canvas')
  copy.querySelectorAll('canvas').forEach((c, k) => {
    const img = document.createElement('img')
    img.src = live[k].toDataURL('image/png')
    img.alt = live[k].getAttribute('aria-label') || ''
    img.width = live[k].width
    c.replaceWith(img)
  })
  copy.querySelectorAll('.tooltip, [data-noexport]').forEach((e) => e.remove())
  copy.querySelectorAll('svg').forEach((s) => s.setAttribute('xmlns', 'http://www.w3.org/2000/svg'))
  return copy
}

export function reportHtml(root: HTMLElement, title: string): string {
  const body = standalone(root).outerHTML
  return `<!doctype html>
<html lang="${i18n.global.locale.value}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title.replace(/</g, '&lt;')}</title>
<style>body { margin: 0; background: #f4f4f1; } ${REPORT_CSS}</style>
</head>
<body>
${body}
</body>
</html>
`
}

/** the PDF: the page printed from a hidden frame (the browser's own "Save as PDF") */
export function printHtml(html: string): void {
  const frame = document.createElement('iframe')
  frame.style.cssText = 'position:fixed;right:0;bottom:0;width:0;height:0;border:0'
  document.body.appendChild(frame)
  frame.srcdoc = html
  frame.onload = () => {
    frame.contentWindow?.focus()
    frame.contentWindow?.print()
    setTimeout(() => frame.remove(), 60000)
  }
}

/** One element of the report drawn as a PNG (through an SVG foreignObject: Chrome, Edge, Firefox). */
async function elementPng(element: HTMLElement, width: number): Promise<Blob> {
  const copy = standalone(element)
  const holder = document.createElement('div')
  holder.className = 'report'
  holder.style.padding = '20px'
  holder.style.width = `${width}px`
  holder.appendChild(copy)
  const style = document.createElement('style')
  style.textContent = REPORT_CSS
  holder.prepend(style)
  document.body.appendChild(holder)
  holder.style.position = 'absolute'
  holder.style.left = '-10000px'
  const height = Math.ceil(holder.getBoundingClientRect().height)
  holder.remove()
  holder.style.position = ''
  holder.style.left = ''
  const xml = new XMLSerializer().serializeToString(holder)
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><foreignObject width="100%" height="100%">${xml}</foreignObject></svg>`
  const image = new Image()
  image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg)
  await image.decode()
  const canvas = document.createElement('canvas')
  canvas.width = width * 2
  canvas.height = height * 2
  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
  return canvasToBlob(canvas)
}

/**
 * images: one per section (as drawn), and each player card in full size; a chart alone when a section cannot be
 * drawn whole (an older browser)
 */
export async function reportImages(
  root: HTMLElement,
  cards: { name: string; canvas: HTMLCanvasElement }[] = [],
): Promise<Blob> {
  const files: ZipEntry[] = []
  const sections = [...root.querySelectorAll<HTMLElement>('[data-section]')]
  for (const [k, section] of sections.entries()) {
    const name = `${String(k + 1).padStart(2, '0')}-${slug(section.dataset.title || section.dataset.section)}`
    try {
      files.push({ name: `${name}.png`, data: await elementPng(section, 900) })
    } catch {
      let n = 0
      for (const svg of section.querySelectorAll('svg'))
        files.push({ name: `${name}-${++n}.png`, data: await svgToBlob(svg, '#ffffff') })
      for (const canvas of section.querySelectorAll('canvas'))
        files.push({ name: `${name}-${++n}.png`, data: await canvasToBlob(canvas) })
    }
  }
  for (const card of cards)
    files.push({
      name: `${t('football.report.file.card')}-${slug(card.name)}.png`,
      data: await canvasToBlob(card.canvas),
    })
  return zip(files)
}

type Cell = string | number | boolean | null | undefined

/** tables for a spreadsheet, as the Excel of the interface's language reads them: French = semicolons and decimal
 * commas, English = commas and decimal points; UTF-8 with its mark */
function csv(rows: Cell[][]): string {
  const french = i18n.global.locale.value === 'fr'
  const separator = french ? ';' : ','
  const cell = (v: Cell) => {
    if (v == null) return ''
    const number = typeof v === 'number' ? String(Math.round(v * 100) / 100) : null
    const text = number != null ? (french ? number.replace('.', ',') : number) : String(v)
    return /[;,"\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
  }
  return '﻿' + rows.map((r) => r.map(cell).join(separator)).join('\r\n') + '\r\n'
}

export function reportCsv({
  players,
  events,
  teamName,
  label,
  ballDone,
}: {
  players: PlayerStats[]
  events: MatchEvent[]
  teamName: (team: string | null | undefined) => string
  label: (p: { id: string; name?: string | null }) => string
  ballDone: boolean
}): Promise<Blob> {
  const metrics = METRICS.filter((m) => ballDone || !m.ball)
  const yes = t('football.report.csv.yes')
  const no = t('football.report.csv.no')
  const head = (key: string) => t(`football.report.csv.${key}`)
  const people = csv([
    [
      head('player'),
      head('team'),
      head('goalkeeper'),
      ...metrics.map((m) => (m.unit ? `${metricLabel(m.key)} (${m.unit})` : metricLabel(m.key))),
    ],
    ...players.map((p) => [
      label(p),
      teamName(p.team),
      p.role === 'goalkeeper' ? yes : '',
      ...metrics.map((m) => p.stats[m.key]),
    ]),
  ])
  const flag = (v: boolean | undefined) => (v == null ? '' : v ? yes : no)
  const actions = csv([
    [
      head('time'),
      head('seconds'),
      head('action'),
      head('team'),
      head('player'),
      head('to'),
      head('success'),
      head('onTarget'),
      head('ownGoal'),
      'x (m)',
      'y (m)',
    ],
    ...events.map((e) => [
      clock(e.t),
      e.t,
      t(`football.action.${e.type}`),
      teamName(e.team),
      e.player ? label({ id: e.player }) : '',
      e.to ? label({ id: e.to }) : '',
      flag(e.success),
      flag(e.on_target),
      e.own_goal ? yes : '',
      e.x_m,
      e.y_m,
    ]),
  ])
  return zip([
    { name: `${t('football.report.file.players')}.csv`, data: people },
    { name: `${t('football.report.file.actions')}.csv`, data: actions },
  ])
}

/**
 * JSON: match.json's shape (format nitomatch.match), kept to the chosen players and their actions, with what was
 * asked in `export`
 */
export function reportJson(
  document: MatchDocument,
  {
    players,
    sections,
    title,
    template,
  }: { players: PlayerStats[]; sections: string[]; title: string; template: string },
) {
  const ids = new Set(players.map((p) => p.id))
  return {
    ...document,
    players: document.players.filter((p) => ids.has(p.id)),
    events: (document.events || []).filter((e) => !e.player || ids.has(e.player) || e.type === 'goal'),
    export: { title, template, sections, players: [...ids], made: new Date().toISOString(), by: 'nitomatch' },
  }
}

export const kpi = (v: number | null | undefined, unit = '', digits = 0): string =>
  v == null ? '–' : `${num(v, digits)}${unit}`
export { withUnit }
