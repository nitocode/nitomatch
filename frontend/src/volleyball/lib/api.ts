/**
 * The calls to the volleyball routes of the NitoMatch server (/api/volleyball, see
 * backend/nitomatch/sports/volleyball/api.py). Every answer is JSON; a refusal carries its reason in `detail`,
 * in the language sent with the request.
 *
 * Teams are always 'A' and 'B': A starts on the half y < length/2 of the court plan (the end called "A" on the
 * marking screen). Court plan, metres: x across (0..9), y along (0..18), the net at y = 9, z up. Players are
 * `A1`..`A8`, `B1`..`B8`. Times are seconds of the video.
 */
import { i18n } from '../../i18n'
import type { Engine } from './engine'
import type { Left } from '../../lib/left'

export const API = '/api/volleyball'

export type Team = 'A' | 'B'
export const TEAMS: Team[] = ['A', 'B']
export type Said = { en: string; fr: string }

// ---- jobs ---------------------------------------------------------------------------------------------------
export type JobState = 'waiting' | 'running' | 'done' | 'failed' | 'cancelled'

export interface Step {
  label: string
  kind: string
  state: string
  progress: number | null
  duration_s: number | null
  /** seconds of video the step goes through */
  video_s: number | null
}

export interface Job {
  id: string
  match: string
  /** analyse, video */
  kind: string
  state: JobState
  error: string | null
  /** address of what the job made (a video), when it makes one */
  result: string | null
  log: string[]
  started: number
  finished: number | null
  duration_s: number
  /** the time the running analysis still takes (lib/left.ts) */
  left?: Left | null
  steps: Step[]
}

// ---- matches ------------------------------------------------------------------------------------------------
export type Status = 'new' | 'detected' | 'analysed'
export type Level = 'beginner' | 'club' | 'competitive' | 'pro'
export type CourtKind = 'indoor' | 'beach'
export type Net = 'men' | 'women' | 'mixed' | number
export type TeamSaid = { name: string; color: string }

export interface VideoFile {
  path: string
  name: string
  folder: string
  size_mb: number
}

export interface Summary {
  score: Record<Team, number>
  sets: Record<Team, number>[]
  rallies: number
  longest_rally_s: number | null
}

export interface MatchCard {
  id: string
  name: string
  date: string | null
  video: string | null
  teams: Record<Team, TeamSaid>
  status: Status
  /** the version of the analysis: vb ours, va bokc's (lib/engine.ts) */
  engine: Engine
  job: string | null
  summary: Summary | null
}

export interface ViewInfo {
  id: number
  at_s: number
  seconds: number | null
  share: number | null
  marked: boolean
  rms_px: number | null
  quality: Quality | null
}

export interface MatchInfo {
  id: string
  name: string
  date: string | null
  teams: Record<Team, TeamSaid>
  status: Status
  engine: Engine
  level: Level | null
  court: { kind: CourtKind; net: Net }
  /** names the owner gave, by player id */
  players: Record<string, { name: string | null; number: number | null }>
  video: { name: string; path: string; url: string }
  job: Job | null
  fps: number | null
  size: [number, number] | null
  duration_s: number | null
  /** longest first; before the video is read: one view, id 0 */
  views: ViewInfo[]
  corrections: Correction[]
}

export interface NewMatch {
  name: string
  video: string
  date?: string | null
  level?: Level | null
  court?: { kind: CourtKind; net: Net }
  teams?: Record<Team, TeamSaid>
  engine?: Engine
}

export type MatchChanges = Partial<Pick<MatchInfo, 'name' | 'date' | 'level' | 'court' | 'teams' | 'players'>>

// ---- the court, marked on a view ----------------------------------------------------------------------------
export type Point = [number, number]
export type Quality = 'good' | 'fair' | 'poor'

export interface CourtSize {
  length: number
  width: number
  net_height: number
  attack_line: number | null
}

export interface Clicks {
  points: Record<string, Point>
  lines: Record<string, Point[]>
}

export interface Fit {
  rms_px: number
  quality: Quality
  points: { name: string; error_px: number; error_m: number | null }[]
  lines: { name: string; rms_px: number | null }[]
  camera: { position: [number, number, number]; fov_deg: number }
}

/** the court's lines (and net_bottom, post_left, post_right) through the fitted camera */
export type Outline = { name: string; px: Point[] }[]

export interface Mark {
  name: string
  x: number
  y: number
  z: number
}

export interface CourtLine {
  name: string
  a: [number, number, number]
  b: [number, number, number]
}

/** The marking screen of a view. Pixels are those of the picture at its full size (`size`). */
export interface ViewState {
  id: number
  picture: string
  picture_enhanced: string
  size: [number, number]
  at_s: number
  seconds: number | null
  court: CourtSize
  marks: Mark[]
  lines: CourtLine[]
  clicks: Clicks
  fit: Fit | null
  outline: Outline | null
}

// ---- results (match.json, sport "volleyball") ---------------------------------------------------------------
export interface Rate {
  total: number
  won: number
  rate: number | null
}

export type Zone = 'left' | 'middle' | 'right' | 'back'
export const ZONES: Zone[] = ['left', 'middle', 'right', 'back']

export interface ZoneAttack {
  total: number
  kills: number
  errors: number
  blocked: number
  efficiency: number | null
}

export interface TeamStats {
  points: number
  points_serving: number
  points_receiving: number
  opponent_errors: number
  /** rallies received -> won */
  side_out: Rate
  /** rallies served -> won */
  break_point: Rate
  serve: {
    total: number
    aces: number
    errors: number
    ace_rate: number | null
    error_rate: number | null
    speed_kmh: number | null
    top_speed_kmh: number | null
  }
  /** good: followed by a set and an attack */
  reception: { total: number; errors: number; good: number; good_rate: number | null }
  attack: {
    total: number
    kills: number
    errors: number
    blocked: number
    kill_rate: number | null
    /** (kills - errors - blocked) / total */
    efficiency: number | null
    speed_kmh: number | null
    top_speed_kmh: number | null
    by_zone: Record<Zone, ZoneAttack>
    /** attacks after a reception / after a dig: total, kills, rate */
    first_ball: Rate
    transition: Rate
  }
  set: { total: number; distribution: Record<Zone, number> }
  block: { total: number; points: number; touches: number }
  dig: { total: number }
  /** balls sent over without an attack */
  free_balls: number
  /** points given to the opponent */
  errors: number
  touches_per_rally: number | null
  /** points in a row */
  runs: { longest: number }
  /** rallies shorter than `definitions.rally_short_s`, between the two, longer than `definitions.rally_long_s` */
  rallies: { short: Rate; medium: Rate; long: Rate }
  distance_m: number | null
  jumps: number | null
}

export interface TeamResult {
  id: Team
  name: string
  color: string
  stats: TeamStats
}

export type TouchKind = 'serve' | 'reception' | 'set' | 'attack' | 'block' | 'dig' | 'free_ball' | 'other'
export const TOUCH_KINDS: TouchKind[] = ['serve', 'reception', 'set', 'attack', 'block', 'dig', 'free_ball', 'other']
/** the kinds counted per player (a free ball is counted with the team) */
export type CountedKind = Exclude<TouchKind, 'free_ball'>
export const COUNTED_KINDS: CountedKind[] = ['serve', 'reception', 'set', 'attack', 'block', 'dig', 'other']

export interface PlayerStats {
  distance_m: number | null
  top_speed_kmh: number | null
  sprints: number | null
  jumps: number | null
  jump_height_m: number | null
  touches: Record<CountedKind, number>
  points: number
  aces: number
  kills: number
  blocks: number
  errors: number
  attack: { total: number; kills: number; errors: number; blocked: number; efficiency: number | null }
  serve: { total: number; aces: number; errors: number }
  reception: { total: number; errors: number }
}

export interface PlayerResult {
  id: string
  team: Team
  name: string | null
  number: number | null
  role: 'libero' | null
  color: string | null
  seen_s: number
  stats: PlayerStats
  /** rows along y (0..length), values along x (0..width) */
  heatmap: { cell_m: number; share: number[][] } | null
}

export type Reason =
  | 'ace'
  | 'serve_error'
  | 'kill'
  | 'attack_error'
  | 'block'
  | 'blocked_out'
  | 'net'
  | 'ball_down'
  | 'out'
  | 'fault'
  | 'unknown'
export const REASONS: Reason[] = [
  'ace',
  'serve_error',
  'kill',
  'attack_error',
  'block',
  'blocked_out',
  'net',
  'ball_down',
  'out',
  'fault',
  'unknown',
]

export interface Rally {
  type: 'rally'
  id: number
  t: number
  end_t: number
  duration_s: number
  set: number
  view: number
  serving: Team | null
  server: string | null
  winner: Team | null
  reason: Reason
  /** the player who made the point or the error */
  by: string | null
  score_after: Record<Team, number> | null
  /** touches seen, times the ball went over the net */
  touches: number
  crossings: number
  landing: { x: number; y: number; in: boolean; side: Team } | null
  confident: boolean
  reviewed: boolean
  source: 'auto' | 'user'
  ignored?: boolean
}

export interface Touch {
  type: 'touch'
  t: number
  rally: number
  player: string | null
  team: Team | null
  kind: TouchKind
  /** where the ball was touched */
  x: number | null
  y: number | null
  z: number | null
  /** where it went (next touch or landing) */
  to: { x: number; y: number } | null
  speed_kmh: number | null
  jump_height_m: number | null
  /** attacks and sets: where along the net, seen by the team */
  zone: Zone | null
  result: 'point' | 'error' | 'blocked' | 'continue' | null
}

export type Theme = 'serve' | 'reception' | 'attack' | 'block' | 'defence' | 'setting' | 'rhythm' | 'physical' | 'team'

export interface Advice {
  id: string
  theme: Theme
  good: boolean
  finding: Said
  advice: Said
  drill?: Said
}

export type HighlightKind = 'long_rally' | 'ace' | 'kill' | 'block' | 'save' | 'comeback' | 'decisive'

export interface Highlight {
  id: string
  kind: HighlightKind
  rally: number
  t: number
  end_t: number
  /** 0..1, how good a moment */
  score: number
  title: Said
  why: Said
}

export interface MatchCourt extends CourtSize {
  kind: CourtKind
}

export interface Results {
  format: 'nitomatch.match'
  version: string
  sport: 'volleyball'
  generator: { name: string; version: string }
  definitions: Record<string, number | string | null>
  match: {
    name: string
    date: string | null
    level: string | null
    court: MatchCourt
    sources: { name: string; fps: number; duration_s: number; analysed_s: number; width: number; height: number }[]
    views: { id: number; seconds: number; marked: boolean; camera: { position: number[]; fov_deg: number } | null }[]
    score: {
      /** rallies won in this video */
      points: Record<Team, number>
      /** per set, points */
      sets: Record<Team, number>[]
      sets_won: Record<Team, number>
    }
    /** share of the rallies' time the ball is seen: low = fewer details */
    ball: { tracked: number | null }
  }
  /** A then B */
  teams: TeamResult[]
  players: PlayerResult[]
  /** in time order; `type` tells which */
  events: (Rally | Touch)[]
  advice: Advice[]
  highlights: Highlight[]
}

// ---- what the owner corrects --------------------------------------------------------------------------------
export interface RallyChanges {
  winner?: Team | null
  reason?: Reason
  serving?: Team
  ignored?: boolean
  start?: number
  end?: number
}
export interface RallyAdded {
  end: number
  winner: Team | null
  reason?: Reason
  serving?: Team
}
export interface TouchChanges {
  kind?: TouchKind
  player?: string | null
  ignored?: boolean
}
/** A rally is named by its start time `t` (as it was found), a touch by its time. */
export type RallyCorrection = { t: number; set: RallyChanges }
export type AddedRally = { t: number; add: RallyAdded }
export type TouchCorrection = { touch: number; set: TouchChanges }
export type Correction = RallyCorrection | AddedRally | TouchCorrection

export const isAdded = (c: Correction): c is AddedRally => 'add' in c
export const isTouchCorrection = (c: Correction): c is TouchCorrection => 'touch' in c
export const isRallyCorrection = (c: Correction): c is RallyCorrection => 'set' in c && !('touch' in c)

// ---- what is drawn over the video, the 3D scene, the videos made --------------------------------------------
export interface TrackedPlayer {
  id: string
  team: Team
  /** pixels of the video */
  box: [number, number, number, number]
  /** metres on the court plan */
  court: Point
  /** not seen on this frame: placed between the frames around it */
  est?: boolean
}

export interface Tracks {
  fps: number
  start: number
  end: number
  /** the frames analysed in the window */
  frames: number[]
  t: number[]
  players: TrackedPlayer[][]
  /** pixels of the video */
  ball: (Point | null)[]
  /** true: the ball was not seen there, it is placed along its flight */
  ball_est?: boolean[]
  /** the piece of flight of each frame: the trail joins two frames of the same piece only (-1: no ball) */
  ball_piece?: number[]
  /** metres, when the flight is known */
  ball_court: ([number, number, number] | null)[]
}

/** The players and the ball of the picture the video shows (what the live plan of the court draws). */
export interface ShownFrame {
  t: number
  players: TrackedPlayer[]
  ball: Point | null
  ballCourt: [number, number, number] | null
}

export interface ReplayTouch {
  /** index of the replay frame */
  i: number
  t: number
  player: string | null
  team: Team | null
  kind: TouchKind
  x: number
  y: number
  z: number
}

export interface Replay {
  court: MatchCourt
  rally: Rally
  fps: number
  start_s: number
  end_s: number
  /** one entry per replay frame */
  t: number[]
  players: {
    id: string
    team: Team
    color: string
    name: string | null
    number: number | null
    /** per frame: 17 x [x, y, z] metres (COCO order), null when not seen */
    joints: (number[][] | null)[]
  }[]
  ball: ([number, number, number] | null)[]
  touches: ReplayTouch[]
}

/** Everybody seen on one picture, and the player the analysis made of each one (null: not a player). */
export interface LineupState {
  /** the time of the picture (a frame read) */
  t: number
  frame: number
  view: number
  people: { box: [number, number, number, number]; id: string | null }[]
  /** the pictures a line-up was saved on, one per view at most */
  saved: { view: number; frame: number; t: number }[]
}

/** Who plays on one picture: those picked with their identity, the others are not players. */
export interface LineupSaid {
  view: number
  frame: number
  players: { box: number[]; id: string }[]
  others: { box: number[] }[]
}

export type Scope = 'match' | 'rallies' | 'highlights'

export interface RenderOptions {
  lang: 'en' | 'fr'
  /** whole video, rallies only (dead time cut), highlights reel */
  scope: Scope
  score: boolean
  court: boolean
  players: boolean
  names: boolean
  ball_trail: boolean
  /** on the court plan: the ball's path of the rally, touch after touch (numbered) */
  arrows: boolean
  touches: boolean
  speed: boolean
  /** the rally's or the highlight's title, at its start */
  titles: boolean
  // the details of the layers above
  sets: boolean
  serving: boolean
  rings: boolean
  numbers: boolean
  trail: boolean
  plan_players: boolean
  plan_ball: boolean
  /** size of everything drawn, 0.6 to 1.6 */
  scale: number
  /** opacity of everything drawn over the picture, 0.2 to 1 */
  opacity: number
  score_pos: Corner
  plan_pos: Corner
  logo_pos: Corner
  /** the panels' shape: square with corners, rounded with a title band, light with a line */
  theme: HudTheme
  accent: string
  panel: string
  text: string
  ball_color: string
  /** the teams' colours on the video; empty: the match's */
  team_colors: [string, string]
  club_name: string
  /** the club's logo (asset sent to /api/assets/logo) */
  logo: string
  highlights_max?: number
}

export type HudTheme = 'esport' | 'broadcast' | 'minimal'
/** What the videos of a match show and how: the options of a video but its scope. */
export type HudLook = Omit<RenderOptions, 'scope' | 'highlights_max'>
export interface HudTemplate {
  name: string
  hud: HudLook
}

/** top left, top right, bottom left, bottom right */
export type Corner = 'TL' | 'TR' | 'BL' | 'BR'

export interface Render {
  name: string
  url: string
  size_mb: number
  made: string | number
  options: RenderOptions
}

// ---- the calls ----------------------------------------------------------------------------------------------
function reason(data: { detail?: unknown }): string {
  if (typeof data.detail === 'string') return data.detail
  if (Array.isArray(data.detail))
    return data.detail
      .map((d) => d?.msg ?? '')
      .filter(Boolean)
      .join(' · ')
  return ''
}

/** One call to the server: its JSON answer, or an Error that says why it was refused. */
export async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { 'Accept-Language': i18n.global.locale.value }
  const options: RequestInit = { method, headers }
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json'
    options.body = JSON.stringify(body)
  }
  const response = await fetch(url, options)
  const data = response.status === 204 ? {} : await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(reason(data) || `${response.status} ${response.statusText}`)
  return data as T
}

const m = (id: string) => `${API}/matches/${encodeURIComponent(id)}`

export const api = {
  state: () => call<{ gpu: string | null; ffmpeg: boolean; jobs: Job[] }>('GET', `${API}/state`),
  videos: () => call<VideoFile[]>('GET', `${API}/videos`),
  /** room for a video sent from the browser */
  disk: () => call<{ free_bytes: number; video_folders: string[] }>('GET', `${API}/disk`),
  /** a video sent from this browser to the PC, with its progress (0..1) */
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
      request.onerror = () => reject(new Error(i18n.global.t('volleyball.new.interrupted')))
      request.send(file)
    })
  },

  matches: () => call<MatchCard[]>('GET', `${API}/matches`),
  create: (data: NewMatch) => call<{ id: string }>('POST', `${API}/matches`, data),
  match: (id: string) => call<MatchInfo>('GET', m(id)),
  update: (id: string, data: MatchChanges) => call<MatchInfo>('PATCH', m(id), data),
  remove: (id: string) => call<void>('DELETE', m(id)),
  videoUrl: (id: string) => `${m(id)}/video`,
  frameUrl: (id: string, t: number) => `${m(id)}/frame?t=${t}`,

  analyse: (id: string, redo = false) => call<Job>('POST', `${m(id)}/analyse`, { redo }),
  job: (job: string) => call<Job>('GET', `${API}/jobs/${encodeURIComponent(job)}`),
  cancel: (job: string) => call<Job>('POST', `${API}/jobs/${encodeURIComponent(job)}/cancel`, {}),

  view: (id: string, view: number) => call<ViewState>('GET', `${m(id)}/views/${view}`),
  pictureUrl: (id: string, view: number, enhanced = false) =>
    `${m(id)}/views/${view}/picture${enhanced ? '?enhanced=1' : ''}`,
  fit: (id: string, view: number, clicks: Clicks) =>
    call<{ fit: Fit | null; outline: Outline | null; error: string | null }>(
      'POST',
      `${m(id)}/views/${view}/fit`,
      clicks,
    ),
  saveView: (id: string, view: number, clicks: Clicks) => call<ViewState>('PUT', `${m(id)}/views/${view}`, clicks),
  clearView: (id: string, view: number) => call<ViewState>('DELETE', `${m(id)}/views/${view}`),

  results: (id: string) => call<Results>('GET', `${m(id)}/results`),
  review: (id: string, corrections: Correction[]) =>
    call<{ match: MatchInfo; results: Results | null }>('PUT', `${m(id)}/review`, { corrections }),
  tracks: (id: string, start: number, end: number) => call<Tracks>('GET', `${m(id)}/tracks?start=${start}&end=${end}`),
  replay: (id: string, rally: number) => call<Replay>('GET', `${m(id)}/replay?rally=${rally}`),

  lineup: (id: string, t: number) => call<LineupState>('GET', `${m(id)}/lineup?t=${t}`),
  saveLineup: (id: string, said: LineupSaid) =>
    call<{ job: Job | null; match: MatchInfo }>('PUT', `${m(id)}/lineup`, said),
  clearLineup: (id: string) => call<{ job: Job | null; match: MatchInfo }>('DELETE', `${m(id)}/lineup`),

  hud: (id: string) => call<{ saved: boolean; hud: HudLook }>('GET', `${m(id)}/hud`),
  saveHud: (id: string, look: HudLook) => call<{ saved: boolean; hud: HudLook }>('PUT', `${m(id)}/hud`, look),
  templates: () => call<HudTemplate[]>('GET', `${API}/hud/templates`),
  saveTemplate: (name: string, hud: HudLook) => call<HudTemplate[]>('POST', `${API}/hud/templates`, { name, hud }),
  deleteTemplate: (name: string) => call<HudTemplate[]>('DELETE', `${API}/hud/templates/${encodeURIComponent(name)}`),

  /** a video of the match: its scope, and what of its HUD changes (the rest is the match's HUD) */
  render: (id: string, options: Partial<RenderOptions>) => call<Job>('POST', `${m(id)}/render`, options),
  /** one picture of the video at `t` drawn as a video made with these options would be (JPEG) */
  async previewRender(id: string, options: Partial<RenderOptions>, t: number, signal?: AbortSignal): Promise<Blob> {
    const response = await fetch(`${m(id)}/render/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept-Language': i18n.global.locale.value },
      body: JSON.stringify({ ...options, t }),
      signal,
    })
    if (!response.ok) {
      const data = await response.json().catch(() => ({}))
      throw new Error(reason(data) || `${response.status} ${response.statusText}`)
    }
    return response.blob()
  },
  renders: (id: string) => call<Render[]>('GET', `${m(id)}/renders`),
  removeRender: (id: string, name: string) => call<void>('DELETE', `${m(id)}/renders/${encodeURIComponent(name)}`),
  fileUrl: (id: string, name: string) => `${m(id)}/files/${encodeURIComponent(name)}`,
  bundleUrl: (id: string) => `${m(id)}/bundle`,
  /** a bundle already on this computer made a match */
  importLocal: (data: { bundle: string; video?: string; name?: string; replace?: boolean }) =>
    call<{ id: string }>('POST', `${API}/import/local`, data),
}

export const isRunning = (job: Pick<Job, 'state'> | null | undefined): boolean =>
  !!job && ['waiting', 'running'].includes(job.state)

/** Share of a job done, 0 to 1: its steps weighted by how long each usually takes. */
const WEIGHT: Record<string, number> = { detect: 0.9, results: 0.04, video: 0.9, highlights: 0.9 }
export function share(job: Job | null | undefined): number {
  if (!job) return 0
  const total = job.steps.reduce((sum, step) => sum + (WEIGHT[step.kind] ?? 0.05), 0) || 1
  let done = 0
  for (const step of job.steps) {
    const weight = WEIGHT[step.kind] ?? 0.05
    if (step.state === 'done') done += weight
    else if (step.state === 'running') done += weight * (step.progress ?? 0)
  }
  return Math.min(1, done / total)
}

/** The rallies and the touches of a results document, each kind apart. */
export const ralliesOf = (doc: Results | null | undefined): Rally[] =>
  (doc?.events || []).filter((e): e is Rally => e.type === 'rally')
export const touchesOf = (doc: Results | null | undefined): Touch[] =>
  (doc?.events || []).filter((e): e is Touch => e.type === 'touch')
