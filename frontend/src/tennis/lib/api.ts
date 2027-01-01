// The tennis API (/api/tennis/...): its jobs (a video each), their preparation, their results (match.json).

import { detailMessage, type NoRoom } from '../../lib/room'
import { api as core } from '../../lib/api'
import type { HudOptions as FullHud, HudStore, HudTemplate, Scene } from '../../table-tennis/lib/hud'
import type { TableSearch } from '../../table-tennis/lib/api'
import type { ReplayScene } from '../../lib/replay'
import type { PlayerSearch, PlayersSeen } from '../../table-tennis/lib/api'
import { sendVideo } from '../../lib/send'
import type { Left } from '../../lib/left'

export type Side = 'A' | 'B'
export type Point = [number, number]
export type JobStatus = 'uploaded' | 'queued' | 'processing' | 'done' | 'error' | 'cancelled'
export type Level = 'beginner' | 'club' | 'competitive' | 'pro'
// "groundstroke": a forehand or a backhand, the video does not tell which
export type Kind = 'serve' | 'return' | 'forehand' | 'backhand' | 'groundstroke' | 'volley' | 'smash' | 'lob' | 'drop'
export const KINDS: Kind[] = [
  'serve',
  'return',
  'forehand',
  'backhand',
  'groundstroke',
  'volley',
  'smash',
  'lob',
  'drop',
]
export type Hand = 'left' | 'right'
/** a player's racket hand: given by the user, read from all their shots, or right by default (not read) */
export interface ReadHand {
  hand: Hand
  how: 'given' | 'read' | 'default'
  sure: number
  read?: Hand
}
export const LEVELS: Level[] = ['beginner', 'club', 'competitive', 'pro']

export interface HudOptions {
  lang: 'fr' | 'en'
  accent: string
  scoreboard: boolean
  corner: 'TL' | 'TR' | 'BL' | 'BR'
  trail: boolean
  bounces: boolean
  shots: boolean
}

export interface ScoreStart {
  sets: [number, number]
  games: [number, number]
  points: [number, number]
  server: Side | null
}

export interface Override {
  shots?: Record<string, string>
  winner?: Side | null
  ignore?: boolean
}

export interface Settings {
  corners: Point[]
  /** the time of the picture they were placed on (seconds of the whole video) */
  corners_t?: number | null
  mode: 'singles' | 'doubles'
  names: [string, string]
  /** padel: the four, two per pair */
  players?: string[][]
  /** padel: the time of the picture they were named on (left, then right), when it was one */
  players_t?: number | null
  /** padel: the racket hand of each, as `players`; '': not said */
  player_hands?: ('' | Hand)[][]
  near_at_start: '' | Side
  format: number
  score_start: ScoreStart
  level: Level
  /** a player left out: read from the video */
  hands: Partial<Record<Side, Hand>>
  trim: [number, number] | null
  init_time: number
  focal: number | null
  point_overrides: Record<string, Override>
  /** padel: all of table tennis's settings (tennis/lib/hud.ts) */
  hud: HudOptions | FullHud
}

export interface Job {
  id: string
  filename: string
  status: JobStatus
  stage: string | null
  progress: number
  /** the time the running analysis still takes (lib/left.ts) */
  left?: Left | null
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
  created_at: number
  finished_at?: number
}

export interface Score {
  sets: [number, number]
  games: [number, number]
  points: [number, number]
  labels: [string, string]
  server: number
  tiebreak: boolean
  done: boolean
  history: [number, number][]
  ends: [number, number]
  text: string
}

export interface Flight {
  speed_kmh: number
  contact_z: number
  apex_m: number
  net_clearance_m: number | null
  bounce: Point | null
  bounce_t: number | null
  bounce_seen: boolean
  ok: boolean
  path?: [number, number, number][]
  path_dt?: number
}

export interface Hit {
  wall?: 'side' | 'back' | 'unknown' | 'side_back' | 'back_side'
  wall_times?: number[]
  wall_t?: number
  variant?: string
  relabelled?: boolean
  t: number
  slot: number
  /** padel: who of the four played it (see Match.people) */
  player?: number
  end: number
  side: number
  pos: Point
  serve: boolean
  kind: Kind
  flight?: Flight
  speed_kmh?: number
  direction?: 'cross' | 'middle' | 'line' | 'angle'
  depth?: 'short' | 'middle' | 'deep'
  stroke?: 'forehand' | 'backhand'
  two_handed?: boolean
  second?: boolean
  net_clearance?: number
}

export interface Rally {
  t0: number
  t1: number
  outcome: 'in' | 'out' | 'net' | 'unknown'
  fault: boolean
  hits: Hit[]
}

export interface MatchPoint {
  id: number
  t0: number
  t1: number
  server: number
  server_end: number | null
  deuce: boolean | null
  serve_seen: boolean
  first_fault: boolean
  winner: number
  winner_end: number | null
  broadcast_winner_end?: number
  incomplete?: boolean
  how: 'ace' | 'winner' | 'error' | 'double_fault' | 'corrected' | 'unknown'
  outcome: string
  sure: number
  corrected: boolean
  missed_before: number
  score_before: Score
  score_after: Score
  rallies: Rally[]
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

export interface PlayerStats {
  points_won: number
  points: number
  first_serve_in: Ratio
  double_faults: Ratio
  aces: number
  won_on_first: Ratio
  won_on_second: Ratio
  return_won: Ratio
  winners: number
  errors: number
  shots: Partial<Record<Kind, number>>
  speed: Record<string, { mean: number; max: number; n: number }>
  depth: { short: number; middle: number; deep: number; n: number }
  direction: { cross: number; middle: number; line: number; angle: number; n: number }
  return_depth: { short: number; middle: number; deep: number; n: number }
  net_clearance: Mean
  behind_baseline: Mean
  off_centre: Mean
  at_net: Ratio
  run_per_point: Mean
}

/** padel: one of the four, pair A's two then pair B's */
export interface Person {
  name: string
  side: 0 | 1
  hand: Hand
  hand_how: 'given' | 'default'
  shots: number
  distance_m: number
  /** 0 to 100, estimated from the metres and the shots: the lowest, and what was left at the end */
  energy_min: number
  energy_end: number
}

export interface Advice {
  id: string
  kind: 'work' | 'strength'
  weight: number
  fr: { finding: string; advice: string; drill: string }
  en: { finding: string; advice: string; drill: string }
}

export interface Match {
  format: 'nitomatch.match'
  sport: 'tennis' | 'padel'
  version: string
  video: { fps: number; samples_per_s: number; width: number; height: number; duration_s: number; offset_s?: number }
  court: { corners: Point[] }
  hands?: Record<Side, ReadHand>
  /** padel; missing from the analyses made before the four were told apart */
  people?: Person[]
  scoring: Record<string, number | boolean>
  mode: 'singles' | 'doubles'
  names: [string, string]
  level: Level
  points: MatchPoint[]
  score: Score
  stats: {
    '0': PlayerStats
    '1': PlayerStats
    match: { points: number; rally_mean: number | null; rally_max: number | null; short_rallies: Ratio }
  }
  heatmap: { cell_m: number; x0: number; grids: Record<'0' | '1', number[][]> }
  advice: Record<'0' | '1', Advice[]>
  settings: Settings
  timings: { analyse_s: number; render_s?: number }
}

export interface Tracks {
  sps: number
  t0: number
  side: number[]
  pos: ([number | null, number | null] | null)[][]
}

const NO_ANSWER = 'no answer from the server'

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

export function racketApi(padel: boolean) {
  const BASE = padel ? '/api/padel' : '/api/tennis'
  return {
    jobs: () => fetch(`${BASE}/jobs`).then((r) => json<Job[]>(r)),
    job: (id: string) => fetch(`${BASE}/jobs/${id}`).then((r) => json<Job>(r)),
    remove: (id: string) => fetch(`${BASE}/jobs/${id}`, { method: 'DELETE' }).then((r) => json<{ ok: boolean }>(r)),
    cancel: (id: string) => post(`${BASE}/jobs/${id}/cancel`, {}).then((r) => json<Job>(r)),
    snap: (id: string, corners: Point[], t: number) =>
      post(`${BASE}/jobs/${id}/court/snap`, { corners, t }).then((r) =>
        json<{ corners: Point[]; how: string; error_px?: number }>(r),
      ),
    /** who plays from which end when the part to analyse starts */
    findPlayers: (id: string, asked: PlayerSearch, signal?: AbortSignal) =>
      post(`${BASE}/jobs/${id}/players/find`, asked, signal).then((r) => json<{ found: PlayersSeen | null }>(r)),
    start: (id: string, settings: Settings) => post(`${BASE}/jobs/${id}/start`, settings).then((r) => json<Job>(r)),
    correct: (id: string, changes: Partial<Settings>) =>
      post(`${BASE}/jobs/${id}/correct`, changes).then((r) => json<Job>(r)),
    redraw: (id: string) => post(`${BASE}/jobs/${id}/render`, {}).then((r) => json<Job>(r)),
    match: (id: string) => fetch(`${BASE}/jobs/${id}/match.json`).then((r) => json<Match>(r)),
    tracks: (id: string, t0: number, t1: number, every = 1) =>
      fetch(`${BASE}/jobs/${id}/tracks?t0=${t0.toFixed(2)}&t1=${t1.toFixed(2)}&every=${every}`).then((r) =>
        json<Tracks>(r),
      ),
    /** the 3D scene of a point, by its place in the match (tennis only) */
    replay: (id: string, point: number) =>
      fetch(`${BASE}/jobs/${id}/replay/${point}`).then((r) => json<ReplayScene>(r)),
    hudPreview: async (id: string, hud: HudOptions, t: number) => {
      const r = await post(`${BASE}/jobs/${id}/hud/preview?t=${t.toFixed(2)}`, hud)
      if (!r.ok) throw new Error(`${r.status}`)
      return URL.createObjectURL(await r.blob())
    },
    frameUrl: (id: string, t: number) => `${BASE}/jobs/${id}/frame?t=${t.toFixed(2)}`,
    thumbUrl: (id: string) => `${BASE}/jobs/${id}/thumbnail`,
    videoUrl: (id: string, v?: number) => `${BASE}/jobs/${id}/video${v ? `?v=${v}` : ''}`,
    analysedUrl: (id: string) => `${BASE}/jobs/${id}/analysed`,
    downloadUrl: (id: string) => `${BASE}/jobs/${id}/video?download=true`,
    matchUrl: (id: string) => `${BASE}/jobs/${id}/match.json?download=true`,
    upload: (file: File, onProgress: (f: number) => void) =>
      sendVideo<Job>(`${BASE}/jobs`, file, onProgress, NO_ANSWER),
  }
}

/** what only padel has: its court found by itself, its HUD seen before the analysis and on the match, HUDs saved by name */
const PADEL = '/api/padel'
const picture = async (r: Response) => (r.ok ? r.blob() : json<Blob>(r))
export const padelApi = {
  findCourt: (id: string, so_far: Partial<TableSearch> & { start: number; refused: number[] }, signal?: AbortSignal) =>
    post(`${PADEL}/jobs/${id}/court/find`, so_far, signal).then((r) => json<TableSearch>(r)),
  hudSample: (
    id: string,
    asked: { corners: Point[]; t: number; players: string[][]; near_at_start: '' | Side; hud: FullHud; scene: Scene },
    signal?: AbortSignal,
  ) => post(`${PADEL}/jobs/${id}/hud/sample`, asked, signal).then(picture),
  hudPreview: (id: string, hud: FullHud, t: number, signal?: AbortSignal) =>
    post(`${PADEL}/jobs/${id}/hud/preview?t=${t.toFixed(2)}`, hud, signal).then(picture),
}
export const padelHudStore: HudStore = {
  templates: () => fetch(`${PADEL}/hud/templates`).then((r) => json<HudTemplate[]>(r)),
  save: (name, hud) => post(`${PADEL}/hud/templates`, { name, hud }).then((r) => json<HudTemplate[]>(r)),
  remove: (name) =>
    fetch(`${PADEL}/hud/templates/${encodeURIComponent(name)}`, { method: 'DELETE' }).then((r) =>
      json<HudTemplate[]>(r),
    ),
  logo: { send: async (file) => (await core.uploadLogo(file)).id, url: core.assetUrl },
}

export const DEFAULT_HUD: HudOptions = {
  lang: 'fr',
  accent: '#c8f03c',
  scoreboard: true,
  corner: 'TR',
  trail: true,
  bounces: true,
  shots: true,
}

export function clock(s: number): string {
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${sec.toString().padStart(2, '0')}`
}

export const pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v * 100)} %`)
