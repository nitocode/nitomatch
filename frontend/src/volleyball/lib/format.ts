/** Numbers and words of the volleyball screens, in the language of the interface. `null` (not computed) is a dash. */
import { i18n } from '../../i18n'
import type { PlayerResult, Rally, Results, Said, Team, TeamSaid } from './api'

const fr = () => i18n.global.locale.value === 'fr'
const locale = () => (fr() ? 'fr-FR' : 'en-GB')
export const DASH = '–'

export const number = (v: number | null | undefined, digits = 0): string =>
  v == null || Number.isNaN(v)
    ? DASH
    : new Intl.NumberFormat(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v)

export const withUnit = (v: number | null | undefined, unit: string, digits = 0): string =>
  v == null || Number.isNaN(v) ? DASH : `${number(v, digits)} ${unit}`

export const metres = (v: number | null | undefined, digits = 1): string => withUnit(v, 'm', digits)
export const kmh = (v: number | null | undefined): string => withUnit(v, 'km/h', 0)

/** A share 0..1 as a percentage: "46 %" */
export const percent = (share: number | null | undefined): string =>
  share == null || Number.isNaN(share) ? DASH : `${Math.round(share * 100)}${fr() ? ' %' : '%'}`

/** An attack efficiency (-1..1) as volleyball sheets print it: "+32 %", "-8 %" */
export const efficiency = (v: number | null | undefined): string => {
  if (v == null || Number.isNaN(v)) return DASH
  const pct = Math.round(v * 100)
  return `${pct > 0 ? '+' : ''}${pct}${fr() ? ' %' : '%'}`
}

/** A moment of the video: "2:05" */
export const clock = (s: number | null | undefined): string => {
  if (s == null || Number.isNaN(s)) return DASH
  const m = Math.floor(s / 60)
  return `${m}:${String(Math.floor(s - 60 * m)).padStart(2, '0')}`
}

/** A short time: "7.4 s" */
export const seconds = (v: number | null | undefined, digits = 1): string => withUnit(v, 's', digits)

/** A computing or playing time: "8 s", "2 min 31", "1 h 05" */
export const duration = (s: number | null | undefined): string => {
  if (s == null || Number.isNaN(s)) return DASH
  const t = Math.max(0, Math.round(s))
  if (t < 60) return `${t} s`
  if (t < 3600) return `${Math.floor(t / 60)} min ${String(t % 60).padStart(2, '0')}`
  const minutes = Math.round(t / 60)
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')}`
}

/** A date as people write it: "30 November 2026" (the text itself when it is not a date). */
export const longDate = (text: string | null | undefined): string => {
  if (!text) return ''
  const date = new Date(`${text}T12:00:00`)
  return Number.isNaN(date.getTime())
    ? text
    : date.toLocaleDateString(locale(), { day: 'numeric', month: 'long', year: 'numeric' })
}

/** The text of an advice or a highlight in the language of the interface. */
export const said = (text: Said | null | undefined): string => (text ? (fr() ? text.fr : text.en) || text.en : '')

/** The colours of the two teams when none was given. */
export const TEAM_COLOURS: Record<Team, string> = { A: '#4fd8ff', B: '#ffb547' }
export const teamColour = (teams: Partial<Record<Team, TeamSaid>> | null | undefined, team: Team | null): string =>
  team ? teams?.[team]?.color || TEAM_COLOURS[team] : '#8ea3b7'

/** A team's name, else "Team A". */
export const teamName = (teams: Partial<Record<Team, TeamSaid>> | null | undefined, team: Team | null): string =>
  team ? teams?.[team]?.name?.trim() || i18n.global.t('volleyball.team', { id: team }) : DASH

/** The teams of a results document, by id. */
export const teamsOf = (doc: Results | null | undefined): Record<Team, TeamSaid> => {
  const out: Record<Team, TeamSaid> = {
    A: { name: '', color: TEAM_COLOURS.A },
    B: { name: '', color: TEAM_COLOURS.B },
  }
  for (const team of doc?.teams || []) out[team.id] = { name: team.name, color: team.color || TEAM_COLOURS[team.id] }
  return out
}

/** A player as the lists show them: their name, else "#7", else their id ("A3"). */
export const playerLabel = (
  p: Pick<PlayerResult, 'id' | 'name' | 'number'> | { id: string; name?: string | null; number?: number | null },
): string => p.name?.trim() || (p.number != null ? `#${p.number}` : p.id)

/** A player's label from their id, looked up in the results (the id itself when unknown). */
export const playerName = (doc: Results | null | undefined, id: string | null | undefined): string => {
  if (!id) return DASH
  const found = doc?.players.find((p) => p.id === id)
  return found ? playerLabel(found) : id
}

/** "12-10": a score, A first. */
export const score = (s: Record<Team, number> | null | undefined): string => (s ? `${s.A}-${s.B}` : DASH)

/** What ended a rally, in a few words: "Ace", "Attack error"... */
export const reasonLabel = (rally: Pick<Rally, 'reason'>): string => i18n.global.t(`volleyball.reason.${rally.reason}`)

/** File sizes: "12 MB", "1.4 GB" */
export const megabytes = (mb: number | null | undefined): string => {
  if (mb == null) return DASH
  return mb >= 1000
    ? `${number(mb / 1000, 1)} ${fr() ? 'Go' : 'GB'}`
    : `${number(mb, mb < 10 ? 1 : 0)} ${fr() ? 'Mo' : 'MB'}`
}

/** When a file was made: a number of seconds since 1970, or a date as text. */
export const madeAt = (made: string | number | null | undefined): string => {
  if (made == null || made === '') return ''
  const date = typeof made === 'number' ? new Date(made * 1000) : new Date(made)
  return Number.isNaN(date.getTime())
    ? String(made)
    : date.toLocaleString(locale(), { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
