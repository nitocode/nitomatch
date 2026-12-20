/**
 * Where a match stands, from its info (api.match / api.matches): the five steps the owner goes through, which
 * one is next, and how far a running job is. Shared by the home page and the match header.
 */
import { isRunning, type Job, type MatchInfo, type Rate } from './api'

export type StepId = 'videos' | 'calibration' | 'analysis' | 'names' | 'results'
/** the tabs of a match (the words of its address) */
export type Tab = 'analysis' | 'players' | 'questions' | 'results' | 'export' | 'video' | 'calibrate' | 'tag'

/** The steps of a match; their label is `football.steps.<id>`, what to do for one `football.next.<id>`. */
export const STEPS: { id: StepId; tab: Tab }[] = [
  { id: 'videos', tab: 'analysis' },
  { id: 'calibration', tab: 'analysis' }, // each camera: /football/matches/<id>/calibrate/<camera>
  { id: 'analysis', tab: 'analysis' },
  { id: 'names', tab: 'players' },
  { id: 'results', tab: 'results' },
]

export interface StepState {
  id: StepId
  tab: Tab
  done: boolean
  /** "3/10" players named */
  detail: string
}

export interface Progress {
  steps: StepState[]
  next: StepState | null
  running: boolean
  /** share of the running job done (0..1), null when nothing runs */
  share: number | null
  /** what to do now: `football.next.<what>`, in which tab */
  action: { what: StepId | 'follow'; tab: Tab }
  count: number
}

/** share of a job done (0..1): finished steps, plus the running one's own progress */
export function jobShare(job: Pick<Job, 'steps'> | null | undefined): number {
  if (!job?.steps?.length) return 0
  const done = job.steps.filter((s) => s.state === 'done').length
  const running = job.steps.find((s) => s.state === 'running')
  return Math.min(1, (done + (running?.progress || 0)) / job.steps.length)
}

export function progress(m: MatchInfo): Progress {
  const cams = m.cameras || []
  const done: Record<StepId, boolean> = {
    videos: cams.length > 0 && cams.every((c) => c.video_found),
    calibration: cams.length > 0 && cams.every((c) => c.calibrated || c.calibrates_itself),
    analysis: cams.length > 0 && cams.every((c) => c.detected) && !!m.fused,
    names: !!m.players && m.named >= m.players,
    results: !!m.results,
  }
  const running = isRunning(m.job)
  const steps = STEPS.map((s) => ({
    ...s,
    done: done[s.id],
    detail: s.id === 'names' && m.players ? `${m.named}/${m.players}` : '',
  }))
  const next = steps.find((s) => !s.done) || null
  return {
    steps,
    next,
    running,
    share: running ? jobShare(m.job) : null,
    // a running analysis first, then the first step not done, else the results
    action: running
      ? { what: 'follow', tab: 'analysis' }
      : next
        ? { what: next.id, tab: next.tab }
        : { what: 'results', tab: 'results' },
    count: steps.filter((s) => s.done).length,
  }
}

/**
 * Seconds of computing left in a job: the running step from its own pace (time so far / progress), the steps
 * to come from the rates measured on this PC (timings: seconds per minute of video, per kind of step).
 * `sure`: every step could be estimated. null when nothing can be said.
 */
export function remaining(
  job: Pick<Job, 'steps'> | null | undefined,
  rates: Record<string, Rate> = {},
): { seconds: number; sure: boolean } | null {
  if (!job?.steps?.length) return null
  let seconds = 0
  let sure = true
  let any = false
  for (const s of job.steps) {
    if (['done', 'failed', 'cancelled'].includes(s.state)) continue
    const rate = rates[s.kind]?.s_per_min
    const planned = rate != null && s.video_s ? (rate * s.video_s) / 60 : null
    if (s.state === 'running' && (s.progress ?? 0) >= 0.03 && s.duration_s) {
      seconds += (s.duration_s * (1 - (s.progress ?? 0))) / (s.progress ?? 1)
      any = true
    } else if (planned != null) {
      seconds += planned * (1 - (s.progress || 0))
      any = true
    } else {
      sure = false
    }
  }
  return any ? { seconds, sure } : null
}
