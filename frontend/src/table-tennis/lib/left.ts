/** The time an analysis still takes, in words: whole minutes, as an estimate is not worth more. */
import type { Job } from './api'

type Say = (key: string, values?: Record<string, unknown>) => string

export function timeLeft(job: Pick<Job, 'status' | 'left'>, t: Say): string {
  if (job.status !== 'processing' || !job.left) return ''
  const { s, sure } = job.left
  if (s === null) return t('tt.job.measuring')
  if (sure && s < 60) return t('tt.job.leftSoon')
  const minutes = Math.max(1, Math.round(s / 60))
  const h = Math.floor(minutes / 60)
  const time = h ? `${h} h ${String(minutes % 60).padStart(2, '0')}` : `${minutes} min`
  return t(sure ? 'tt.job.left' : 'tt.job.leftAtLeast', { time })
}
