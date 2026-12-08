/**
 * The owner's corrections of the actions of a football match (match file, known.corrections), as the Video tab
 * holds them: which action a correction is about, and how to say it in a line.
 */
import type { MatchEvent } from './api'

export type ActionKind = 'goal' | 'shot' | 'pass' | 'interception' | 'save'
export const ACTION_KINDS: ActionKind[] = ['goal', 'shot', 'pass', 'interception', 'save']
export const ICON: Record<string, string> = {
  goal: '⚽',
  shot: '🎯',
  save: '🧤',
  interception: '✋',
  pass: '→',
  none: '✕',
}

/** A correction: the fields of the engine's `Correction` (backend config.py). Players are given by their name. */
export interface Correction {
  /** match seconds: the corrected action's own time, or where an action is added */
  t: number
  kind: ActionKind | 'none'
  /** who scored, shot, passed, intercepted or saved; null: whoever the analysis found */
  player?: string | null
  assist?: string | null
  no_assist?: boolean
  on_target?: boolean | null
  saved_by?: string | null
  saved?: boolean | null
  to?: string | null
  /** a goal to add with nobody named: the team that scored */
  team?: string | null
  /** an action the analysis did not find */
  new?: boolean
  /** none: the kind of action that did not happen there */
  what?: string | null
}

/** ...and what became of it in the actions computed last */
export interface CorrectionState extends Correction {
  state: 'applied' | 'pending' | 'failed'
  /** the action it changed or added (none when it removed one) */
  event: { type: string; t: number } | null
  why: string | null
}

export interface Corrections {
  corrections: CorrectionState[]
  /** changes the actions do not have yet */
  pending: number
  /** actions were computed for this match */
  computed: boolean
  positions: boolean
  /** about how long computing the actions again takes on this PC */
  seconds: number | null
}

/** two times are the same action's (they are kept to the tenth of a second) */
const same = (a: number, b: number) => Math.abs(a - b) < 0.06

/** Is correction `c` about action `e`? The action it landed on when the actions were computed with it, else the
 *  action of its kind at its very time. */
export function landsOn(c: CorrectionState, e: MatchEvent): boolean {
  if (c.state === 'applied' && c.event) return c.event.type === e.type && same(c.event.t, e.t)
  if (c.kind === 'none' || c.new) return false
  return c.kind === e.type && same(c.t, e.t)
}

/** The fields of a correction alone (what is sent back to the server). */
export function bare(c: Correction): Correction {
  const { t, kind, player, assist, no_assist, on_target, saved_by, saved, to, team, what } = c
  return { t, kind, player, assist, no_assist, on_target, saved_by, saved, to, team, new: c.new, what }
}

type Say = (key: string, values?: Record<string, unknown>) => string

/** A correction in a line: "Goal: Tom, assist by Sam", "Not a shot". `teamName`: a team id -> its name. */
export function describe(c: Correction, t: Say, teamName: (id: string | null | undefined) => string): string {
  const who = c.player || (c.kind === 'goal' && c.team ? teamName(c.team) : t('football.fix.asFoundShort'))
  switch (c.kind) {
    case 'none':
      return t(`football.fix.not.${c.what}`)
    case 'goal':
      return (
        t(c.new ? 'football.fix.say.goalAdded' : 'football.fix.say.goal', { who }) +
        (c.assist
          ? t('football.actionText.assist', { who: c.assist })
          : c.no_assist
            ? t('football.fix.say.noAssist')
            : '')
      )
    case 'shot': {
      const stopped = c.saved_by
        ? t('football.fix.say.savedBy', { who: c.saved_by })
        : c.saved === true
          ? t('football.fix.say.saved')
          : c.saved === false
            ? t('football.fix.say.notSaved')
            : ''
      const target = c.on_target === true ? 'shotOn' : c.on_target === false ? 'shotOff' : 'shot'
      return t(`football.fix.say.${target}`, { who }) + stopped
    }
    case 'pass':
      return c.to
        ? t('football.actionText.pass', { from: who, to: c.to })
        : t('football.actionText.passMissed', { who })
    case 'interception':
      return t('football.actionText.interception', { who })
    default:
      return t('football.actionText.save', { who })
  }
}

/** Why a correction could not be applied, from what the engine says (in English, for its log). */
export function whyNot(c: CorrectionState, t: Say): string {
  const why = c.why || ''
  if (/is not a player of the analysis/.test(why)) return t('football.fix.why.player', { who: c.player })
  if (/^no \w+ found around that time/.test(why)) return t('football.fix.why.nothing')
  if (/no goalkeeper is found/.test(why)) return t('football.fix.why.keeper')
  return t('football.fix.why.other')
}
