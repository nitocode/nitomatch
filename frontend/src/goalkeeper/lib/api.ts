/**
 * The calls to the goalkeeper routes of the NitoMatch server (/api/goalkeeper, see
 * backend/nitomatch/sports/football/goalkeeper/api.py). The videos themselves are football's: they are listed and
 * sent with its own calls (football/lib/api.ts).
 */
import { call, isRunning, type Job } from '../../football/lib/api'
import type { ReplayScene } from './replay3d'

export const API = '/api/goalkeeper'
export { isRunning, type Job }

export type GoalFormat = 'eleven' | 'eight' | 'five' | 'futsal'
export type Status = 'new' | 'scanned' | 'detected' | 'analysed'
export type Kind = 'dive' | 'block' | 'jump' | 'catch' | 'distribution'
export type Outcome = 'save' | 'goal' | 'off_target' | 'unknown'
export type Handling = 'caught' | 'parried'
export type Side = 'left' | 'centre' | 'right'
export type Height = 'low' | 'mid' | 'high'

export interface Goal {
  id: string
  width_m: number
  height_m: number
  spot_m: number | null
  area_m: [number, number] | null
  box_m: [number, number] | null
  arc_m: number | null
  hold_s: number
}

export interface Summary {
  shots: number
  saves: number
  goals: number
  unknown: number
  save_rate: number | null
}

export interface Session {
  id: string
  name: string
  date: string | null
  goalkeeper: string | null
  goal: string | null
  video: string | null
  status: Status
  job: string | null
  summary: Summary | null
}

export interface ViewInfo {
  id: number
  seconds: number
  sequences: number
  at_s: number
  marked: boolean
  rms_px: number | null
  camera: { x_m: number; behind_m: number; height_m: number } | null
}

export interface Sequence {
  id: number
  start_s: number
  end_s: number
  view: number | null
  skip: boolean
}

export interface Pin {
  frame: number
  x: number
  y: number
}

/** What the owner changed on the action nearest `t`, or an action they added there. */
export interface Correction {
  t: number
  sequence?: number | null
  set?: Record<string, unknown>
  add?: Record<string, unknown>
}

export interface SessionInfo {
  id: string
  name: string
  date: string | null
  goalkeeper: { name: string | null; height_m: number | null } | null
  goal: { format: string; width_m?: number; height_m?: number } | null
  video: { name: string | null; path: string | null; url: string }
  status: Status
  job: Job | null
  fps: number | null
  size: [number, number] | null
  duration_s: number | null
  sequences: Sequence[]
  views: ViewInfo[]
  pins: Pin[]
  corrections: Correction[]
}

export type Point = [number, number]

export interface Clicks {
  lens: string
  side: 'behind' | 'front'
  marks: Record<string, Point>
  lines: Record<string, Point[]>
}

export interface Fit {
  rms_px: number
  marks: { name: string; px: number }[]
  lines: { name: string; px: number | null }[]
  camera: { x_m: number; behind_m: number; height_m: number }
  field_of_view_deg: number
}

export interface Outline {
  frame: Point[][]
  grid: Point[][]
}

export interface ViewState {
  id: number
  picture: string
  size: [number, number]
  at_s: number
  seconds: number
  goal: Goal
  marks: string[]
  lines: string[]
  lenses: string[]
  clicks: Clicks
  fit: Fit | null
  outline: Outline | null
}

export interface Note {
  id: string
  good: boolean | null
  text: { fr: string; en: string }
}

export interface Position {
  x_m: number
  depth_m: number
  ball_m?: number | null
  angle_deg?: number | null
  off_line_m?: number | null
  open_left_m?: number | null
  open_right_m?: number | null
  /** How the goalkeeper was placed: by their feet on the ground, or by their size (a camera on the ground). */
  source?: 'feet' | 'size'
  from?: { x_m: number; y_m: number; source?: 'ground' | 'size' | 'user' | null } | null
}

export interface Action {
  id: string
  sequence: number | null
  t: number
  end_s: number
  frame: number
  kind: Kind
  outcome: Outcome | null
  handling: Handling | null
  sure: boolean
  side: Side | null
  height: Height | null
  shot: { t: number; source: 'ball' | 'estimated' | 'user' } | null
  keeper: {
    move_s?: number | null
    recovery_s?: number | null
    sideways_m?: number | null
    reach_m?: number | null
    reach_height_m?: number | null
    speed_ms?: number | null
    airborne?: boolean
    scale?: 'goal' | 'body'
    set?: boolean
    set_speed_ms?: number
    stance_m?: number
    hands?: Height
    reaction_s?: number | null
    hold_s?: number
    how?: 'throw' | 'kick'
  }
  position: Position | null
  zone: { column: Side; row: Height; x_m?: number; z_m?: number } | null
  replay_of: string | null
  source: 'auto' | 'user'
  ignored?: boolean
  notes: Note[]
}

export interface Split {
  shots: number
  saves: number
  goals: number
  save_rate: number | null
}

export interface DiveSide {
  count: number
  reach_m: number | null
  move_s: number | null
  /** The dives measured in front of a marked goal, and their average reach. */
  on_goal: number
  reach_goal_m: number | null
}

export interface Stats extends Summary {
  seconds: number
  actions: number
  replays: number
  off_target: number
  caught: number
  parried: number
  kinds: Record<Kind, number>
  sides: Record<Side, Split>
  heights: Record<Height, Split>
  zones: Record<string, { saves: number; goals: number }>
  dives: {
    count: number
    left: DiveSide
    right: DiveSide
    move_s: number | null
    reach_m: number | null
    best_reach_m: number | null
    airborne: number
  }
  set: { known: number; set: number; share: number | null }
  reaction_s: number | null
  reactions: number
  recovery_s: number | null
  position: {
    known: number
    depth_m: number | null
    off_line_m: number | null
    off_line_side_m: number | null
    angles: number
    by_size: number
  }
  distribution: {
    count: number
    throws: number
    kicks: number
    hold_s: number | null
    longest_hold_s: number | null
    over_limit: number
    sides: Record<Side, number>
  }
}

export interface Advice {
  id: string
  theme: string
  good: boolean
  finding: { fr: string; en: string }
  advice: { fr: string; en: string }
}

export interface Document {
  version: string
  match: {
    name: string | null
    date: string
    goal: Goal
    views: { id: number; seconds: number; marked: boolean }[]
  }
  players: { id: string; name: string | null; height_m: number; stats: Stats }[]
  advice: Advice[]
  events: Action[]
}

/** The goalkeeper and the ball on the frames of a stretch of video. */
export interface Tracks {
  fps: number | null
  start?: number
  end?: number
  frames: number[]
  boxes: ([number, number, number, number] | null)[]
  /** the 17 points of the body (COCO order), null when one is not seen */
  points: (Point | null)[][]
  down: boolean[]
  /** x, y, width */
  ball: ([number, number, number] | null)[]
}

const s = (id: string) => `${API}/sessions/${encodeURIComponent(id)}`

export const api = {
  state: () => call<{ gpu: string | null; profile: string; jobs: Job[] }>('GET', `${API}/state`),
  goals: () => call<Goal[]>('GET', `${API}/goals`),
  sessions: () => call<Session[]>('GET', `${API}/sessions`),
  create: (data: {
    name: string
    video: string
    date: string | null
    goalkeeper: { name: string; height_m: number | null }
    goal: { format: string }
  }) => call<{ id: string }>('POST', `${API}/sessions`, data),
  session: (id: string) => call<SessionInfo>('GET', s(id)),
  update: (id: string, data: Partial<Pick<SessionInfo, 'name' | 'date' | 'goalkeeper' | 'goal'>>) =>
    call<SessionInfo>('PATCH', s(id), data),
  remove: (id: string) => fetch(s(id), { method: 'DELETE' }).then(() => undefined),
  analyse: (id: string, redo = false) => call<Job>('POST', `${s(id)}/analyse`, { redo }),
  job: (id: string) => call<Job>('GET', `${API}/jobs/${id}`),
  cancel: (id: string) => call<Job>('POST', `${API}/jobs/${id}/cancel`),
  results: (id: string) => call<Document>('GET', `${s(id)}/results`),
  tracks: (id: string, start: number, end: number) => call<Tracks>('GET', `${s(id)}/tracks?start=${start}&end=${end}`),
  replay: (id: string, t0: number, t1: number) =>
    call<ReplayScene>('GET', `${s(id)}/replay?t0=${t0.toFixed(3)}&t1=${t1.toFixed(3)}`),
  review: (id: string, data: { corrections?: Correction[]; pins?: Pin[] }) =>
    call<{ session: SessionInfo; results: Document | null }>('PUT', `${s(id)}/review`, data),
  view: (id: string, view: number) => call<ViewState>('GET', `${s(id)}/views/${view}`),
  fit: (id: string, view: number, clicks: Clicks) =>
    call<{ fit?: Fit; outline?: Outline; error?: string }>('POST', `${s(id)}/views/${view}/fit`, clicks),
  saveView: (id: string, view: number, clicks: Clicks) => call<ViewState>('PUT', `${s(id)}/views/${view}`, clicks),
  clearView: (id: string, view: number) => call<ViewState>('DELETE', `${s(id)}/views/${view}`),
  pictureUrl: (id: string, view: number) => `${s(id)}/views/${view}/picture`,
  fileUrl: (id: string, name: string) => `${s(id)}/files/${name}`,
}

/** Share of a job done, 0 to 1: its steps weighted by how long each usually takes. */
const WEIGHT: Record<string, number> = { scan: 0.02, detect: 0.96, results: 0.02 }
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
