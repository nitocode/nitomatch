/** Numbers and words of the goalkeeper screens, in the language of the interface. */
import { i18n } from '../../i18n'
import type { Action } from './api'

const locale = () => (i18n.global.locale.value === 'fr' ? 'fr-FR' : 'en-GB')

export const number = (v: number | null | undefined, digits = 1): string =>
  v == null
    ? '–'
    : new Intl.NumberFormat(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v)

export const metres = (v: number | null | undefined, digits = 1): string => (v == null ? '–' : `${number(v, digits)} m`)

export const seconds = (v: number | null | undefined): string => (v == null ? '–' : `${number(v, 2)} s`)

export const percent = (share: number | null | undefined): string =>
  share == null ? '–' : `${Math.round(share * 100)}${i18n.global.locale.value === 'fr' ? ' %' : '%'}`

/** A moment of the video: "2:05" */
export const clock = (s: number | null | undefined): string => {
  if (s == null || Number.isNaN(s)) return '–'
  const m = Math.floor(s / 60)
  return `${m}:${String(Math.floor(s - 60 * m)).padStart(2, '0')}`
}

/** The text of a note or an advice in the language of the interface. */
export const said = (text: { fr: string; en: string }): string =>
  i18n.global.locale.value === 'fr' ? text.fr : text.en

/** What an action is, in a few words: "Dive to the left", "Catch", "Throw"... */
export function title(action: Action): string {
  const t = i18n.global.t
  if (action.kind === 'distribution') return t(`goalkeeper.how.${action.keeper.how || 'throw'}`)
  const kind = t(`goalkeeper.kind.${action.kind}`)
  if (action.kind === 'catch' || !action.side || action.side === 'centre') return kind
  return t('goalkeeper.kindTo', { kind, side: t(`goalkeeper.sideTo.${action.side}`) })
}

/** The class of an action's outcome: how its badge is coloured. */
export const tone = (action: Action): string =>
  action.kind === 'distribution'
    ? 'plain'
    : action.outcome === 'save'
      ? 'good'
      : action.outcome === 'goal'
        ? 'bad'
        : action.outcome === 'off_target'
          ? 'plain'
          : 'ask'
