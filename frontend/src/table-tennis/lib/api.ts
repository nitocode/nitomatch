// The table tennis API (/api/table-tennis/...): its jobs (a video each), their preparation, their results
// (match.json, schema/table_tennis.match.schema.json).

import { api as core } from '../../lib/api'
import { detailMessage, type NoRoom } from '../../lib/room'
import { sendVideo } from '../../lib/send'
import type { HudOptions, HudStore, HudTemplate, Scene } from './hud'

export { COLORS } from './hud'

export type Side = 'A' | 'B'
export type Point = [number, number]
export type JobStatus = 'uploaded' | 'queued' | 'processing' | 'done' | 'error' | 'cancelled'
export type Level = 'beginner' | 'club' | 'regional' | 'national'
export const LEVELS: Level[] = ['beginner', 'club', 'regional', 'national']
export type Kind = 'serve' | 'push' | 'flick' | 'topspin' | 'drive' | 'block' | 'smash' | 'chop' | 'lob' | 'stroke'
export const KINDS: Kind[] = ['serve', 'push', 'flick', 'topspin', 'drive', 'block', 'smash', 'chop', 'lob', 'stroke']
export type Depth = 'short' | 'half_long' | 'long'
export type Lane = 'left' | 'middle' | 'right'
export const DEPTHS: Depth[] = ['short', 'half_long', 'long']
export const LANES: Lane[] = ['left', 'middle', 'right']
export type How = 'winner' | 'net' | 'out' | 'missed' | 'serve_fault'
export type Hand = 'left' | 'right'
/** a player's racket hand: given by the user, read from all their strokes, or right by default (not read) */
export interface ReadHand {
  hand: Hand
  how: 'given' | 'read' | 'default'
  sure: number
}

export interface ScoreStart {
  games: [number, number]
  points: [number, number]
  server: Side | null
}

export interface Override {
  winner?: Side | null
  ignore?: boolean
}

export interface Settings {
  corners: Point[]
  /** the time of the picture they were placed on (seconds of the whole video) */
  corners_t?: number | null
  names: [string, string]
  /** who plays from end 0 (the nearest to the camera, or on the left of the picture) at the start */
  end_at_start: '' | Side
  games_to_win: number
  points: 11 | 21
  score_start: ScoreStart
  level: Level
  /** a player left out: read from the video */
  hands: Partial<Record<Side, Hand>>
  trim: [number, number] | null
  /** how the video's first games ended, as the owner says: only the points that lead there are looked for */
  game_scores?: [number, number][]
  point_overrides: Record<string, Override>
  hud: HudOptions
}

export interface Job {
  id: string
  filename: string
  status: JobStatus
  stage: string | null
  progress: number
  /** seconds the running analysis still takes, `s` null while it is measured; `sure`: false when a stage to come was
   *  never timed on this computer; null when nothing is timed (a correction) */
  left?: { s: number | null; sure: boolean } | null
  error: string | null
  /** set when the disk filled up during the analysis */
  error_room?: NoRoom | null
  meta: { width: number; height: number; fps: number; duration_s: number }
  settings: Settings | null
  cancelled_settings?: Settings | null
  has_output: boolean
  video_stale?: boolean
  cancelling?: boolean
  correct_error?: string | null
  /** the run under way, or the last one, is the condensed match */
  only_condensed?: boolean
  condensed?: Condensed | null
  created_at: number
  finished_at?: number
}

/** the condensed match, as it was made; `stale`: the results or the HUD changed since */
export interface Condensed {
  points: number
  duration_s: number
  bytes: number
  made_at: number
  stale: boolean
}

export interface Score {
  games: [number, number]
  points: [number, number]
  server: number
  done: boolean
  history: [number, number][]
  ends: [number, number]
  text: string
}

export interface Landing {
  x: number
  y: number
  t: number
  depth: Depth
  lane: Lane
  /** in fractions of the picture the corners were placed on */
  at: Point
}

export type Spin = 'topspin' | 'backspin'

export interface Hit {
  /** its number in the rally: 1 is the serve */
  n: number
  t: number
  side: number
  end: number
  kind: Kind
  stroke: 'forehand' | 'backhand' | null
  /** the ball lifted or cut; null: its flight does not tell, or a serve; missing: analysed before it was read */
  spin?: Spin | null
  speed_kmh: number | null
  net_clearance_m: number | null
  landing: Landing | null
  pos: Point | null
  at: Point
  seen: boolean
}

/** the ball in space, event by event: from one to the next it flies under `pull` (m/s2 along z: negative, it falls) */
export interface PathStep {
  t: number
  kind: 'serve' | 'bounce' | 'hit'
  end: number
  p: [number, number, number]
  pull: number | null
  seen: boolean
}

export interface MatchPoint {
  id: number
  t0: number
  t1: number
  server: number
  server_end: number
  winner: number
  winner_end: number
  how: How | null
  sure: number
  corrected: boolean
  let?: boolean // the serve may have been played again; absent from the analyses of an older version
  missed_before: number
  score_before: Score
  score_after: Score
  slots: Record<'0' | '1', number>
  strokes: number
  hits: Hit[]
  path: PathStep[]
}

export interface Ratio {
  value: number | null
  num: number
  n: number
}
export interface Mean {
  value: number | null
  n: number
}
export type Phase = 'serve_attack' | 'receive_attack' | 'rally'
export const PHASES: Phase[] = ['serve_attack', 'receive_attack', 'rally']
export type Cell = { n: number; won: number }
export type Grid = Record<Depth, Record<Lane, Cell>>

export interface PlayerStats {
  points_won: number
  points: number
  serve_won: Ratio
  receive_won: Ratio
  serve_faults: Ratio
  serve_direct: Ratio
  receive_errors: Ratio
  phases: Record<Phase, { won: number; lost: number; scoring: Ratio; usage: Ratio }>
  third_ball: { won: number; lost: number }
  lengths: Record<string, Ratio>
  moments: Record<'start' | 'middle' | 'end', Ratio>
  tight: Ratio
  best_run: number
  worst_run: number
  ends: Record<'winners' | 'net' | 'out' | 'missed' | 'serve_fault', number>
  errors: number
  strokes: Record<'forehand' | 'backhand', { n: number; errors: number; winners: number; error_rate: Ratio }>
  kinds: Partial<Record<Kind, number>>
  /** among the strokes whose spin was read; missing: analysed before it was */
  spins?: Record<Spin, number>
  speed: Partial<Record<Kind, { value: number; n: number; max: number }>>
  serve_grid: Grid
  serve_long: Ratio
  serve_same: Ratio & { zone: [Depth, Lane] | null }
  long_serves_attacked: Ratio
  rally_grid: Grid
  rally_long: Ratio
  rally_middle: Ratio
  net_clearance: Mean
  behind_table: Mean
  footwork?: {
    n: number
    moving: number
    depth_cm: number
    lateral_cm: number
    review_s: number
  } | null
  run_per_point: Mean
}

export interface AdviceText {
  finding: string
  advice: string
  drill: string
}
export interface Advice {
  id: string
  kind: 'work' | 'strength'
  phase: 'serve' | 'receive' | 'rally' | 'mind'
  weight: number
  fr: AdviceText
  en: AdviceText
}

export interface Match {
  format: 'nitomatch.match'
  sport: 'table_tennis'
  version: string
  video: { fps: number; width: number; height: number; duration_s: number; offset_s?: number }
  table: { corners: Point[] }
  camera: { position: [number, number, number] }
  hands: Record<Side, ReadHand>
  scoring: { games_to_win: number; points: number }
  names: [string, string]
  level: Level
  points: MatchPoint[]
  score: Score
  stats: {
    '0': PlayerStats
    '1': PlayerStats
    match: {
      points: number
      rally_mean: number | null
      rally_median: number | null
      rally_max: number | null
      seconds_mean: number | null
      play_share: number | null
      lengths: Record<string, number>
      within_four: Ratio
    }
  }
  advice: Record<'0' | '1', Advice[]>
  settings: Settings
  timings: { analyse_s: number; render_s?: number }
}

export interface Tracks {
  fps: number
  t0: number
  side: number[]
  pos: ([number | null, number | null] | null)[][]
  ball: ([number | null, number | null] | null)[]
}

/** what the server found on the corners: in the engine's order, and the middle of each end line */
export interface Snapped {
  corners: Point[]
  how: 'lines' | 'given'
  error_px: number | null
  ends: [Point, Point]
}

/** how much the corners found by themselves can be trusted: 'high' when the edges of the table were seen there */
export type Confidence = 'high' | 'medium'
/** the table found by itself in the picture at `t`; `edges`: the share seen of its least seen side */
export type FoundTable = Snapped & { confidence: Confidence; edges: number; t: number }
/** how far the search is: `best` of those `seen` is to be proposed once it is `done` (null: no table) */
export interface TableSearch {
  looked: number
  of: number
  seen: FoundTable[]
  best: number | null
  done: boolean
  more: boolean
}

/** the two players, found in the picture at `t`: the one at end 0, then at end 1. `clear`: nobody else stood where a
 *  player does */
export interface PlayersSeen {
  t: number
  clear: boolean
  players: PlayerSeen[]
}
/** what to show of the picture at `t`: [x, y, width, height], in pixels of the video */
export interface PlayerSeen {
  t: number
  box: [number, number, number, number]
  /** tennis and padel, where an end can have two: 0 the camera's, 1 the other */
  end?: 0 | 1
}
/** the part of the video looked at, the table confirmed, and the times of the pictures refused. `found_t`: where the
 *  players were found, to look for their faces in the next pictures */
export interface PlayerSearch {
  corners: Point[]
  corners_t: number
  start: number
  end: number | null
  refused: number[]
  found_t?: number
  /** tennis and padel: two players an end in doubles */
  mode?: 'singles' | 'doubles'
}

const NO_ANSWER = 'no answer from the server'
const BASE = '/api/table-tennis'

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    if (r.status >= 502 && r.status <= 504) throw new Error(NO_ANSWER)
    let msg = `${r.status}`
    try {
      const body = await r.json()
      msg = detailMessage(body.detail ?? body)
    } catch {
      /* not JSON */
    }
    throw new Error(msg)
  }
  return r.json() as Promise<T>
}

const post = (url: string, body: unknown, signal?: AbortSignal) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
const picture = async (r: Response) => (r.ok ? r.blob() : json<Blob>(r))

/** what the HUD is drawn on before the analysis: the picture at `t`, its table, and what the scoreboard says */
export interface HudSample extends Pick<Settings, 'corners' | 'names' | 'games_to_win' | 'points'> {
  t: number
  hud: HudOptions
  scene: Scene
}

export const api = {
  jobs: () => fetch(`${BASE}/jobs`).then((r) => json<Job[]>(r)),
  job: (id: string) => fetch(`${BASE}/jobs/${id}`).then((r) => json<Job>(r)),
  remove: (id: string) => fetch(`${BASE}/jobs/${id}`, { method: 'DELETE' }).then((r) => json<{ ok: boolean }>(r)),
  cancel: (id: string) => post(`${BASE}/jobs/${id}/cancel`, {}).then((r) => json<Job>(r)),
  snap: (id: string, corners: Point[], t: number) =>
    post(`${BASE}/jobs/${id}/table/snap`, { corners, t }).then((r) => json<Snapped>(r)),
  /** the table looked for by itself in one more picture, after those of `so_far` */
  findTable: (id: string, so_far: Partial<TableSearch> & { start: number; refused: number[] }, signal?: AbortSignal) =>
    post(`${BASE}/jobs/${id}/table/find`, so_far, signal).then((r) => json<TableSearch>(r)),
  /** who stands at which end when the part to analyse starts */
  findPlayers: (id: string, asked: PlayerSearch, signal?: AbortSignal) =>
    post(`${BASE}/jobs/${id}/players/find`, asked, signal).then((r) => json<{ found: PlayersSeen | null }>(r)),
  start: (id: string, settings: Settings) => post(`${BASE}/jobs/${id}/start`, settings).then((r) => json<Job>(r)),
  correct: (id: string, changes: Partial<Settings>) =>
    post(`${BASE}/jobs/${id}/correct`, changes).then((r) => json<Job>(r)),
  /** the video of an analysed match drawn again, with this HUD from now on */
  redraw: (id: string, hud: HudOptions) => post(`${BASE}/jobs/${id}/render`, { hud }).then((r) => json<Job>(r)),
  /** the condensed match, made from the results as they stand */
  makeCondensed: (id: string) => post(`${BASE}/jobs/${id}/condensed`, {}).then((r) => json<Job>(r)),
  match: (id: string) => fetch(`${BASE}/jobs/${id}/match.json`).then((r) => json<Match>(r)),
  tracks: (id: string, t0: number, t1: number, every = 1) =>
    fetch(`${BASE}/jobs/${id}/tracks?t0=${t0.toFixed(2)}&t1=${t1.toFixed(2)}&every=${every}`).then((r) =>
      json<Tracks>(r),
    ),
  /** the HUD on a picture of an analysed match */
  hudPreview: (id: string, hud: HudOptions, t: number, signal?: AbortSignal) =>
    post(`${BASE}/jobs/${id}/hud/preview?t=${t.toFixed(2)}`, hud, signal).then(picture),
  /** the same before the analysis, on a made-up rally */
  hudSample: (id: string, asked: HudSample, signal?: AbortSignal) =>
    post(`${BASE}/jobs/${id}/hud/sample`, asked, signal).then(picture),
  templates: () => fetch(`${BASE}/hud/templates`).then((r) => json<HudTemplate[]>(r)),
  saveTemplate: (name: string, hud: HudOptions) =>
    post(`${BASE}/hud/templates`, { name, hud }).then((r) => json<HudTemplate[]>(r)),
  deleteTemplate: (name: string) =>
    fetch(`${BASE}/hud/templates/${encodeURIComponent(name)}`, { method: 'DELETE' }).then((r) =>
      json<HudTemplate[]>(r),
    ),
  frameUrl: (id: string, t: number) => `${BASE}/jobs/${id}/frame?t=${t.toFixed(2)}`,
  thumbUrl: (id: string) => `${BASE}/jobs/${id}/thumbnail`,
  videoUrl: (id: string, v?: number) => `${BASE}/jobs/${id}/video${v ? `?v=${v}` : ''}`,
  analysedUrl: (id: string) => `${BASE}/jobs/${id}/analysed`,
  downloadUrl: (id: string) => `${BASE}/jobs/${id}/video?download=true`,
  condensedUrl: (id: string, v: number) => `${BASE}/jobs/${id}/condensed?v=${Math.round(v)}`,
  downloadCondensedUrl: (id: string) => `${BASE}/jobs/${id}/condensed?download=true`,
  matchUrl: (id: string) => `${BASE}/jobs/${id}/match.json?download=true`,
  upload: (file: File, onProgress: (f: number) => void) => sendVideo<Job>(`${BASE}/jobs`, file, onProgress, NO_ANSWER),
}

/** what the HUD designer keeps on this computer: the HUDs saved by name, the logos */
export const hudStore: HudStore = {
  templates: api.templates,
  save: api.saveTemplate,
  remove: api.deleteTemplate,
  logo: { send: async (file) => (await core.uploadLogo(file)).id, url: core.assetUrl },
}

export function clock(s: number): string {
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${sec.toString().padStart(2, '0')}`
}

export const pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v * 100)} %`)
