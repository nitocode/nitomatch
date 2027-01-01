/** The time an analysis still takes, in words, for every sport: whole minutes, as an estimate is not worth more. */

/** as the server gives it (backend nitobad/pace.py): `s` null while it is measured, `sure` false when it is a least */
export type Left = { s: number | null; sure: boolean }

type Say = (key: string, values?: Record<string, unknown>) => string

export function timeLeft(left: Left | null | undefined, t: Say): string {
  if (!left) return ''
  const { s, sure } = left
  if (s === null) return t('timeLeft.measuring')
  if (sure && s < 60) return t('timeLeft.soon')
  const minutes = Math.max(1, Math.round(s / 60))
  const h = Math.floor(minutes / 60)
  const time = h ? `${h} h ${String(minutes % 60).padStart(2, '0')}` : `${minutes} min`
  return t(sure ? 'timeLeft.about' : 'timeLeft.atLeast', { time })
}
