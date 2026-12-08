/** Numbers, times and stat labels of the football screens, in the language of the interface. */
import { i18n } from '../../i18n'
import type { PlayerStats } from './api'

const locale = () => (i18n.global.locale.value === 'fr' ? 'fr-FR' : 'en-GB')

export const num = (v: number | null | undefined, digits = 1): string =>
  v == null ? '–' : new Intl.NumberFormat(locale(), { maximumFractionDigits: digits === 0 ? 0 : 1 }).format(v)

/** A computing time: "8 s", "2 min 31", "1 h 05" */
export const duration = (s: number | null | undefined): string => {
  if (s == null || Number.isNaN(s)) return '–'
  const t = Math.max(0, Math.round(s))
  if (t < 60) return `${t} s`
  if (t < 3600) return `${Math.floor(t / 60)} min ${String(t % 60).padStart(2, '0')}`
  const minutes = Math.round(t / 60)
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')}`
}

/** A moment of the match: "12:05" */
export const clock = (s: number | null | undefined): string => {
  if (s == null || Number.isNaN(s)) return '–'
  const m = Math.floor(s / 60)
  return `${m}:${String(Math.floor(s - 60 * m)).padStart(2, '0')}`
}

/** A date as people write it: "30 November 2026" (the text itself when it is not a date). */
export const longDate = (text: string | null | undefined): string => {
  if (!text) return ''
  const date = new Date(`${text}T12:00:00`)
  return Number.isNaN(date.getTime())
    ? text
    : date.toLocaleDateString(locale(), { day: 'numeric', month: 'long', year: 'numeric' })
}

export interface Metric {
  key: string
  unit: string
  digits: number
  /** from the actions (step `events`), not from the players' movement alone */
  ball?: boolean
}

/** The stats a player has in match.json; their label is `football.metric.<key>`. */
export const METRICS: Metric[] = [
  { key: 'distance_m', unit: 'm', digits: 0 },
  { key: 'top_speed_kmh', unit: 'km/h', digits: 1 },
  { key: 'sprints', unit: '', digits: 0 },
  { key: 'high_intensity_distance_m', unit: 'm', digits: 0 },
  { key: 'time_seen_s', unit: 's', digits: 0 },
  { key: 'time_in_goal_s', unit: 's', digits: 0 },
  { key: 'goals', unit: '', digits: 0, ball: true },
  { key: 'assists', unit: '', digits: 0, ball: true },
  { key: 'shots', unit: '', digits: 0, ball: true },
  { key: 'shots_on_target', unit: '', digits: 0, ball: true },
  { key: 'passes', unit: '', digits: 0, ball: true },
  { key: 'passes_completed', unit: '', digits: 0, ball: true },
  { key: 'pass_accuracy', unit: '%', digits: 0, ball: true },
  { key: 'interceptions', unit: '', digits: 0, ball: true },
  { key: 'saves', unit: '', digits: 0, ball: true },
  { key: 'goals_conceded', unit: '', digits: 0, ball: true },
  { key: 'touches', unit: '', digits: 0, ball: true },
  { key: 'possession_s', unit: 's', digits: 0, ball: true },
]

export const metricLabel = (key: string): string => i18n.global.t(`football.metric.${key}`)

/** stats worked out from others (not in match.json) */
export function derived(stats: Record<string, number | null>): Record<string, number | null> {
  const out = { ...stats }
  out.pass_accuracy = stats.passes ? Math.round((100 * (stats.passes_completed || 0)) / stats.passes) : null
  return out
}

export const metric = (key: string): Metric | undefined => METRICS.find((m) => m.key === key)

/** A time a player spent: "45 s", and from a minute on "2m32 s" ("2 957 s" does not read at a glance) */
export const seconds = (s: number): string => {
  const t = Math.max(0, Math.round(s))
  return t < 60 ? `${t} s` : `${Math.floor(t / 60)}m${String(t % 60).padStart(2, '0')} s`
}

export const withUnit = (value: number | null | undefined, m: Metric): string =>
  value == null ? '–' : m.unit === 's' ? seconds(value) : `${num(value, m.digits)}${m.unit ? ' ' + m.unit : ''}`

/** A player's name, else the shirt number read on the video, else the id the analysis gave. */
export const label = (p: Pick<PlayerStats, 'id' | 'name'> & { number?: number | null }): string =>
  p.name || (p.number != null ? `#${p.number}` : p.id)
