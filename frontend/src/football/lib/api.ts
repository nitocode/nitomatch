/**
 * The calls to the football routes of the NitoMatch server (/api/football, see
 * backend/nitomatch/sports/football/api.py). Every answer is JSON; a refusal carries its
 * reason in `detail`, in the language sent with the request.
 */
import { i18n, type Lang } from '../../i18n'
import type { Correction, Corrections } from './corrections'
import type { Left } from '../../lib/left'

export const API = '/api/football'

export type JobState = 'waiting' | 'running' | 'done' | 'failed' | 'cancelled'

export interface Step {
  label: string
  /** sync, detect, drift, teams, identify, scoreboard, fuse, events, stats, minimap, cut */
  kind: string
  camera: string | null
  state: JobState
  progress: number | null
  duration_s: number | null
  /** seconds of video the step goes through */
  video_s: number | null
}

export interface Job {
  id: string
  match: string
  /** analyse, names, answers, actions, minimap, cut, calibrate, motion */
  kind: string
  state: JobState
  error: string | null
  /** address of what the job made (a video), when it makes one */
  result: string | null
  log: string[]
  started: number
  finished: number | null
  duration_s: number
  /** the time it still takes, when the server says it (volleyball, goalkeeper; football works it out: progress.ts) */
  left?: Left | null
  steps: Step[]
}

export interface Drift {
  moved: boolean
  max_px: number | null
  max_deg: number | null
  turns: number
  shakes: number
  /** a camera that follows play: where it looks is known for every frame (the numbers above are then empty) */
  follows?: boolean
}

export interface Camera {
  id: string
  file: string
  video_found: boolean
  offset_s: number | null
  /** a camera that follows play counts as calibrated once its marks were clicked on several frames */
  calibrated: boolean
  /** ...or will be by the analysis: said to follow play, its marks are found on the video once its movement is known */
  calibrates_itself?: boolean
  /** it turns and zooms to follow play: said by the owner, or seen by the `drift` step */
  follows: boolean
  drift: Drift | null
  detected: boolean
  teams: boolean
  identified: boolean
  video_url: string
  source: string | null
  cut: [number, number | null] | null
  source_url: string
  source_s: number | null
  colours: Record<string, string[]> | null
}

export type GoalkeeperHabit = 'rotating' | 'fixed' | 'none'

export interface Team {
  id: string
  name: string
  colour: string | null
  goalkeeper: GoalkeeperHabit
  goalkeeper_colour: string | null
  size: number | null
  /** players the analysis looks for in this team */
  players: number | null
  /** ...with the default of the game when the match file gives neither a number nor the names */
  squad: number
}

export type PitchKind = 'small' | 'reduced' | 'full'

/** The game of a match: how many play, on which kind of pitch, with a referee or not. */
export interface Game {
  /** players of a team on the pitch, goalkeeper included (5 to 11); null: the match file does not say */
  players_per_side: number | null
  /** ...what the analysis takes then (five-a-side) */
  players: number
  min: number
  max: number
  pitch: PitchKind
  /** null: the match file does not say (there is one when a referee's colour is given: `has_referee`) */
  referee: boolean | null
  has_referee: boolean
  referee_colour: string | null
}

/** The games NitoMatch analyses, to offer before a match exists. */
export interface Formats {
  min: number
  max: number
  default: number
  /** per number of players: the kind of pitch and its usual size */
  pitches: Record<string, { kind: PitchKind; length_m: number; width_m: number; goal_width_m: number }>
}

export interface RosterPlayer {
  name: string
  team: string
  number: number | null
  goalkeeper: boolean
  note: string | null
  /** the name the player had before (a rename follows in names.yaml) */
  was?: string
}

export interface KnownGoal {
  t: number | null
  team: string | null
  scorer: string | null
  assist: string | null
}

export interface Known {
  score: Record<string, number> | null
  goals: KnownGoal[]
  start: number | null
  end: number | null
}

export interface MatchInfo {
  id: string
  name: string
  date: string | null
  cameras: Camera[]
  game: Game
  teams: Team[]
  roster: RosterPlayer[]
  fused: boolean
  results: boolean
  players: number
  named: number
  warnings: string[]
  known: Known
  job: Job | null
  /** a match file that cannot be read: shown, not hidden */
  error?: string
}

export interface VideoFile {
  path: string
  name: string
  folder: string
  size_mb: number
}

export interface VideoAdvice {
  path: string
  name: string
  verdict: 'ok' | 'warn' | 'error'
  items: { level: 'ok' | 'warn' | 'error'; title: string; text: string }[]
  duration_s: number
  width: number
  height: number
  fps: number
  has_audio: boolean | null
  size_mb: number
  detect_minutes: number | null
}

export interface Stage {
  key: string
  label: string
  kind: string
  camera: string | null
  state: 'done' | 'todo' | 'stale' | 'redo'
}

export interface Rate {
  s_per_min: number
  long: boolean
  measured: string
  machine: { gpu?: string | null; profile?: string }
}

export interface TimingRecord {
  id: string
  kind: string
  state: JobState
  started: string
  duration_s: number
  machine: { gpu?: string | null; profile?: string }
  steps: Step[]
}

export interface Timings {
  records: TimingRecord[]
  rates: Record<string, Rate>
  cameras: number
  match_s: number | null
}

/** One player of match.json (schema/football.match.schema.json), plus their role. */
export interface PlayerStats {
  id: string
  name: string | null
  /** the shirt number read on the video, when one was */
  number?: number | null
  team: string | null
  role?: string | null
  track_ids: number[]
  stats: Record<string, number | null>
  heatmap: { cell_m: number; share: number[][] } | null
}

export interface MatchEvent {
  t: number
  type: string
  player?: string
  team?: string | null
  to?: string
  success?: boolean
  on_target?: boolean
  reviewed?: boolean
  own_goal?: boolean
  assist?: string
  keeper?: string
  saved?: boolean
  x_m?: number | null
  y_m?: number | null
  x_to_m?: number | null
  y_to_m?: number | null
}

export interface TeamStats {
  id: string
  name: string | null
  goals: number | null
  possession_share: number | null
  passes: number | null
  passes_completed: number | null
  shots: number | null
  shots_on_target: number | null
}

export interface MatchDocument {
  format: string
  version: string
  sport?: string
  generator: { name: string; version: string }
  definitions: Record<string, unknown> | null
  match: {
    date: string
    pitch: { length_m: number; width_m: number; goal_width_m?: number; size_estimated?: boolean }
    sources: { camera: string; file: string; offset_s: number }[]
    goals_from: string | null
  }
  teams: TeamStats[]
  players: PlayerStats[]
  events: MatchEvent[]
}

export interface Timeline {
  /** seconds per slice of the match */
  bucket_s: number
  /** names of the speed zones, slowest first */
  zones: string[]
  /** player id -> metres run in each slice, seconds spent in each zone */
  players: Record<string, { distance_by_bucket: number[]; zones_s: number[] }>
}

export interface Results {
  match: MatchDocument
  timeline: Timeline | null
  name: string
  date: string | null
  teams: { id: string; name: string }[]
  pending: boolean
}

export type Row = [number, number, number]

export interface Positions {
  pitch: { length_m: number; width_m: number; goal_width_m: number }
  teams: { id: string; name: string }[]
  colours: Record<string, string>
  cameras: Record<string, { offset_s: number; position: [number, number]; video_url: string }>
  players: Record<
    string,
    { name: string | null; number?: number | null; team: string | null; role: string | null; rows: Row[] }
  >
  ball: Row[]
  events: MatchEvent[]
}

export interface ReportTemplate {
  name: string
  sections: string[]
  metrics: string[]
  format: string
  who: string
}

export type BundleKind = 'setup' | 'results' | 'analysis'

/** What an import did: the match (its name here), what the bundle held, which videos this computer has. */
export interface Imported {
  id: string
  name: string
  kind: BundleKind
  videos: { camera: string; name: string; found: boolean }[]
  /** where the match that was here went, when the import took its place */
  aside: string | null
}

/** The match of a bundle is already on this computer: the page asks whether to replace it or import a copy. */
export class ImportConflict extends Error {}

/** The screens that name players and calibrate cameras exchange looser data: described where it is used. */
export type Loose = Record<string, any>

export async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { 'Accept-Language': i18n.global.locale.value }
  const options: RequestInit = { method, headers }
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json'
    options.body = JSON.stringify(body)
  }
  const response = await fetch(url, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(reason(data) || `${response.status} ${response.statusText}`)
  return data as T
}

/** `detail` is a sentence for what the application refuses, a list for a malformed request. */
function reason(data: { detail?: unknown }): string {
  if (typeof data.detail === 'string') return data.detail
  if (Array.isArray(data.detail))
    return data.detail
      .map((d) => d?.msg ?? '')
      .filter(Boolean)
      .join(' · ')
  return ''
}

const m = (id: string) => `${API}/matches/${encodeURIComponent(id)}`
const cam = (id: string, camera: string) => `${m(id)}/calibration/${encodeURIComponent(camera)}`

export const api = {
  state: () => call<{ gpu: string | null; profile: string; ffmpeg: boolean; jobs: Job[] }>('GET', `${API}/state`),
  matches: () => call<MatchInfo[]>('GET', `${API}/matches`),
  match: (id: string) => call<MatchInfo>('GET', m(id)),
  create: (data: Loose) => call<{ id: string }>('POST', `${API}/matches`, data),
  formats: () => call<Formats>('GET', `${API}/formats`),
  remove: (id: string) => call<{ ok: boolean }>('DELETE', m(id)),
  /** video_lang: the language of the texts drawn on the top view videos (the interface's when not given) */
  analyse: (id: string, options: { redo?: string[]; minimap?: boolean; video_lang?: Lang } = {}) =>
    call<Job>('POST', `${m(id)}/analyse`, options),
  // calibration in the browser: the marks and clicks so far, a quick fit, then the real one (a job)
  calibration: (id: string, camera: string) => call<Loose>('GET', cam(id, camera)),
  fitCalibration: (id: string, camera: string, clicks: Loose) => call<Loose>('POST', `${cam(id, camera)}/fit`, clicks),
  saveCalibration: (id: string, camera: string, clicks: Loose) => call<Job>('POST', cam(id, camera), clicks),
  // a camera that follows play (it turns and zooms): said by the owner (null: the video tells), then its movement
  // is measured (a job) before its marks are clicked, on several frames
  setFollows: (id: string, camera: string, follows: boolean | null) =>
    call<Loose>('POST', `${cam(id, camera)}/follows`, { follows }),
  measureMotion: (id: string, camera: string) => call<Job>('POST', `${cam(id, camera)}/motion`, {}),
  /** a camera that follows play, its movement measured: its marks and lines found on the video, then fitted */
  findMarks: (id: string, camera: string) => call<Job>('POST', `${cam(id, camera)}/auto`, {}),
  /** {camera, start, end (null = to the end)} */
  cut: (id: string, part: { camera: string; start: number; end: number | null }) =>
    call<Job>('POST', `${m(id)}/cut`, part),
  /** {score: {A, B}, goals: [{t, team, scorer}], start, end} */
  known: (id: string, facts: Loose) => call<MatchInfo>('POST', `${m(id)}/known`, facts),
  /** the teams (name, colour, goalkeeper, size) and players (name, team, number, was = old name) of the match */
  composition: (id: string, data: Loose) => call<MatchInfo>('POST', `${m(id)}/composition`, data),
  // naming on the video: the boxes of a camera between two moments, and who a box is (saved, not recomputed)
  people: (id: string, camera: string, from: number, to: number) =>
    call<Loose>('GET', `${m(id)}/people/${encodeURIComponent(camera)}?from=${from}&to=${to}`),
  tag: (id: string, camera: string, track: number, at: number, who: string | null) =>
    call<{ tags: Loose[]; pending: boolean }>('POST', `${m(id)}/tag`, { camera, track, at, who }),
  // the colour groups each camera sees, and which team each one is (recomputed at once)
  colours: (id: string) => call<Loose[]>('GET', `${m(id)}/colours`),
  saveColours: (id: string, camera: string, groups: Record<string, string>) =>
    call<Job>('POST', `${m(id)}/colours`, { camera, groups }),
  /** camera '' = a new one */
  replaceVideo: (id: string, camera: string, path: string) =>
    call<{ camera: string }>('POST', `${m(id)}/video`, { camera, path }),
  /** the camera's own video, found on this computer: only its place changes, the results stay */
  locateVideo: (id: string, camera: string, path: string) =>
    call<{ camera: string }>('POST', `${m(id)}/video`, { camera, path, locate: true }),
  stages: (id: string, redo: string[] = [], minimap = false) =>
    call<Stage[]>('GET', `${m(id)}/stages?redo=${encodeURIComponent(redo.join(','))}&minimap=${minimap ? 1 : 0}`),
  job: (jobId: string) => call<Job>('GET', `${API}/jobs/${jobId}`),
  cancel: (jobId: string) => call<Job>('POST', `${API}/jobs/${jobId}/cancel`, {}),
  timings: (id: string) => call<Timings>('GET', `${m(id)}/timings`),
  players: (id: string) => call<Loose[]>('GET', `${m(id)}/players`),
  names: (id: string, names: Record<string, string>) => call<Job>('POST', `${m(id)}/names`, { names }),
  questions: (id: string) => call<{ questions: Loose[]; pending: boolean }>('GET', `${m(id)}/questions`),
  // one answer saved now; the results are recomputed when the owner asks (recompute)
  answer: (id: string, question: Loose, choice: unknown) =>
    call<{ saved: number }>('POST', `${m(id)}/answers`, { answers: [{ question, choice }], recompute: false }),
  undo: (id: string, question: Loose, choice: unknown) =>
    call<{ ok: boolean; pending: boolean }>('POST', `${m(id)}/answers/undo`, { question, choice }),
  skip: (id: string, questionId: string, back = false) =>
    call<{ ok: boolean }>('POST', `${m(id)}/questions/skip`, { id: questionId, back }),
  recompute: (id: string) => call<Job>('POST', `${m(id)}/recompute`, {}),
  // the owner's corrections of the actions: saved in the match file, then the actions and the statistics alone
  // are computed again (seconds)
  corrections: (id: string) => call<Corrections>('GET', `${m(id)}/corrections`),
  saveCorrections: (id: string, corrections: Correction[]) =>
    call<Corrections>('PUT', `${m(id)}/corrections`, { corrections }),
  actions: (id: string) => call<Job>('POST', `${m(id)}/actions`, {}),
  events: (id: string) => call<{ events: MatchEvent[] }>('GET', `${m(id)}/actions`),
  positions: (id: string) => call<Positions>('GET', `${m(id)}/positions`),
  results: (id: string) => call<Results>('GET', `${m(id)}/results`),
  minimap: (id: string, options: { camera?: string; start?: number; duration?: number | null; video_lang?: Lang }) =>
    call<Job>('POST', `${m(id)}/minimap`, options),
  videos: () => call<VideoFile[]>('GET', `${API}/videos`),
  /** room for a video sent from the browser */
  disk: () => call<{ free_bytes: number; video_folders: string[] }>('GET', `${API}/disk`),
  checkVideo: (path: string) => call<VideoAdvice>('GET', `${API}/videos/check?path=${encodeURIComponent(path)}`),
  // the owner's report templates, the same for every match
  templates: () => call<ReportTemplate[]>('GET', `${API}/templates`),
  saveTemplate: (template: ReportTemplate) => call<ReportTemplate[]>('POST', `${API}/templates`, template),
  deleteTemplate: (name: string) => call<ReportTemplate[]>('POST', `${API}/templates/delete`, { name }),

  /** the match as one file for another computer: 'setup', 'results' or 'analysis' (never the videos) */
  bundleUrl: (id: string, kind: BundleKind) => `${m(id)}/bundle?kind=${kind}`,
  /**
   * A bundle sent to this computer. `mode`: 'new', or what to do when the match is already here ('replace' or
   * 'copy'). A refusal for that reason is an `ImportConflict`.
   */
  importBundle(
    file: File,
    mode: 'new' | 'replace' | 'copy' = 'new',
    onProgress?: (share: number) => void,
  ): Promise<Imported> {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest()
      request.open('PUT', `${API}/import?mode=${mode}`)
      request.setRequestHeader('Accept-Language', i18n.global.locale.value)
      request.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress?.(e.loaded / e.total)
      }
      request.onload = () => {
        let data: { detail?: unknown } = {}
        try {
          data = JSON.parse(request.responseText || '{}')
        } catch {
          /* not JSON: the status says it */
        }
        if (request.status < 300) resolve(data as Imported)
        else if (request.status === 409) reject(new ImportConflict(reason(data)))
        else reject(new Error(reason(data) || request.statusText))
      }
      request.onerror = () => reject(new Error(i18n.global.t('football.upload.interrupted')))
      request.send(file)
    })
  },

  frameUrl: (id: string, camera: string, t: number) => `${m(id)}/frame/${encodeURIComponent(camera)}?t=${t}`,
  fileUrl: (id: string, name: string, download = false) => `${m(id)}/files/${name}${download ? '?download=1' : ''}`,

  /** a video sent from this browser to the PC (data/football/videos), with its progress (0..1) */
  upload(file: File, onProgress?: (share: number) => void): Promise<{ path: string; name: string }> {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest()
      request.open('PUT', `${API}/upload?name=${encodeURIComponent(file.name)}`)
      request.setRequestHeader('Accept-Language', i18n.global.locale.value)
      request.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress?.(e.loaded / e.total)
      }
      request.onload = () => {
        let data: { detail?: unknown; path?: string; name?: string } = {}
        try {
          data = JSON.parse(request.responseText || '{}')
        } catch {
          /* not JSON: the status says it */
        }
        if (request.status < 300) resolve(data as { path: string; name: string })
        else reject(new Error(reason(data) || request.statusText))
      }
      request.onerror = () => reject(new Error(i18n.global.t('football.upload.interrupted')))
      request.send(file)
    })
  },
}

export const isRunning = (job: Pick<Job, 'state'> | null | undefined): boolean =>
  !!job && ['waiting', 'running'].includes(job.state)

/** Follows a job until it ends (done, failed or cancelled); calls onUpdate with it each time. Returns how to stop. */
export function followJob(jobId: string, onUpdate: (job: Job) => void, every = 1500): () => void {
  let stopped = false
  const tick = async () => {
    if (stopped) return
    try {
      const job = await api.job(jobId)
      onUpdate(job)
      if (!isRunning(job)) return
    } catch (error) {
      onUpdate({
        id: jobId,
        match: '',
        kind: '',
        state: 'failed',
        error: (error as Error).message,
        result: null,
        log: [],
        started: 0,
        finished: null,
        duration_s: 0,
        steps: [],
      })
      return
    }
    setTimeout(tick, every)
  }
  tick()
  return () => {
    stopped = true
  }
}
