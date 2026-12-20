/** What the owner says of a match (its form on the "new match" page and in the match's settings). */
import type { CourtKind, Level, MatchInfo, Net, Team, TeamSaid } from './api'
import { TEAM_COLOURS } from './format'

export type NetChoice = 'men' | 'women' | 'mixed' | 'custom'
export const NETS: Record<Exclude<NetChoice, 'custom'>, number> = { men: 2.43, women: 2.24, mixed: 2.35 }
export const LEVELS: Level[] = ['beginner', 'club', 'competitive', 'pro']
/** a net lower than a children's one or higher than the men's is a typing mistake */
export const NET_MIN = 1.5
export const NET_MAX = 2.6

export interface MatchForm {
  name: string
  date: string
  level: Level | ''
  kind: CourtKind
  net: NetChoice
  /** metres, when `net` is custom */
  netHeight: number | ''
  teams: Record<Team, TeamSaid>
}

export const emptyForm = (): MatchForm => ({
  name: '',
  date: new Date().toISOString().slice(0, 10),
  level: '',
  kind: 'indoor',
  net: 'men',
  netHeight: '',
  teams: { A: { name: '', color: TEAM_COLOURS.A }, B: { name: '', color: TEAM_COLOURS.B } },
})

export const formOf = (info: MatchInfo): MatchForm => {
  const net = info.court?.net ?? 'men'
  return {
    name: info.name,
    date: info.date || '',
    level: info.level || '',
    kind: info.court?.kind === 'beach' ? 'beach' : 'indoor',
    net: typeof net === 'number' ? 'custom' : net,
    netHeight: typeof net === 'number' ? net : '',
    teams: {
      A: { name: info.teams?.A?.name || '', color: info.teams?.A?.color || TEAM_COLOURS.A },
      B: { name: info.teams?.B?.name || '', color: info.teams?.B?.color || TEAM_COLOURS.B },
    },
  }
}

export const netOf = (form: MatchForm): Net => (form.net === 'custom' ? Number(form.netHeight) : form.net)

export const netOk = (form: MatchForm): boolean =>
  form.net !== 'custom' || (form.netHeight !== '' && form.netHeight >= NET_MIN && form.netHeight <= NET_MAX)

/** the form as the server takes it (the video aside) */
export const said = (form: MatchForm) => ({
  name: form.name.trim(),
  date: form.date || null,
  level: form.level || null,
  court: { kind: form.kind, net: netOf(form) },
  teams: {
    A: { name: form.teams.A.name.trim(), color: form.teams.A.color },
    B: { name: form.teams.B.name.trim(), color: form.teams.B.color },
  },
})
