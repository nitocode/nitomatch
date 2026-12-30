// What is said of a match, as the fields of its form (components/MatchFields.vue) and as the server takes it: before
// the launch, and again on the analysed match.
import type { Hand, Level, ScoreStart, Settings, Side } from './api'

export interface MatchForm {
  names: [string, string]
  /** '' : read from the video */
  hands: { A: '' | Hand; B: '' | Hand }
  /** who plays from end 0 at the start; '': found by the score */
  end: '' | Side
  level: Level
  toWin: number
  to: 11 | 21
  games: [number, number]
  points: [number, number]
  server: '' | Side
}
export type Said = Pick<
  Settings,
  'names' | 'hands' | 'end_at_start' | 'level' | 'games_to_win' | 'points' | 'score_start'
>

const pair = (v: unknown): [number, number] =>
  Array.isArray(v) && v.length === 2 ? [Number(v[0]) || 0, Number(v[1]) || 0] : [0, 0]
const whole = (v: [number, number], most: number): [number, number] =>
  v.map((n) => Math.min(most, Math.max(0, Math.trunc(Number(n)) || 0))) as [number, number]

export function toForm(said: Partial<Said> | null | undefined): MatchForm {
  const score = (said?.score_start ?? {}) as Partial<ScoreStart>
  return {
    names: [said?.names?.[0] ?? '', said?.names?.[1] ?? ''],
    hands: { A: said?.hands?.A ?? '', B: said?.hands?.B ?? '' },
    end: said?.end_at_start ?? '',
    level: said?.level ?? 'club',
    toWin: said?.games_to_win ?? 3,
    to: said?.points === 21 ? 21 : 11,
    games: pair(score.games),
    points: pair(score.points),
    server: score.server ?? '',
  }
}

export function toSaid(form: MatchForm): Said {
  return {
    names: [form.names[0].trim(), form.names[1].trim()],
    // a player left out: their hand is read from all their strokes
    hands: { ...(form.hands.A && { A: form.hands.A }), ...(form.hands.B && { B: form.hands.B }) },
    end_at_start: form.end,
    level: form.level,
    games_to_win: form.toWin,
    points: form.to,
    score_start: {
      games: whole(form.games, form.toWin - 1),
      points: whole(form.points, 40),
      server: form.server || null,
    },
  }
}

/** the form of an analysed match, said again. The final scores given for its games hold for the format and the start
 *  they were given with. */
export function toSaidAgain(form: MatchForm, settings: Settings): Partial<Settings> {
  const said = toSaid(form)
  const before = toSaid(toForm(settings))
  const same = JSON.stringify([said.points, said.score_start]) === JSON.stringify([before.points, before.score_start])
  return same ? said : { ...said, game_scores: [] }
}
