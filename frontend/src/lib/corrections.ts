/**
 * What the owner corrects once a badminton analysis is done (the list beside the video): who won a rally, the
 * name or the player of a shot, a player's racket hand, the names, the score. The draft is what they have changed on screen; the
 * results get it when they ask to compute again (seconds: nothing is detected again, the video is not drawn).
 */
import type { Hand, HitOverride, JobSettings, RallyInfo, Shot, Stats } from './api'

/** the settings a correction may change (backend jobs.CORRECTABLE) */
export type Corrections = Partial<
  Pick<
    JobSettings,
    | 'rally_overrides'
    | 'hit_overrides'
    | 'team_names'
    | 'player_names'
    | 'score_start'
    | 'score_final'
    | 'score_sequence'
    | 'handed'
  >
>

export interface Draft {
  /** rally key -> who won it (-1: no point); absent: what the detection says */
  rally: Record<string, -1 | 0 | 1>
  /** hit frame -> its name, its player; absent: what the rules found */
  hit: Record<string, HitOverride>
  /** player (pid) -> the racket hand the owner chose; absent: what the analysis found */
  hands: Record<string, Hand>
  teams: [string, string]
  /** one name per player, in the order of the players of the analysis */
  players: string[]
  scoreStart: [number, number]
  /** '' when not given */
  scoreFinal: [string, string]
  sequence: string
}

/** the names the owner can give a shot (backend events.SHOT_NAMES) */
export const SHOT_NAMES: Shot[] = [
  'serve_short',
  'serve_long',
  'smash',
  'half_smash',
  'net_kill',
  'clear',
  'drop',
  'slice',
  'reverse_slice',
  'drive',
  'push',
  'block',
  'lift',
  'net_shot',
  'net_spin',
]

/** an override with only what it says */
export function tidy(o: HitOverride | null | undefined): HitOverride {
  const out: HitOverride = {}
  if (o?.shot) out.shot = o.shot
  if (o?.pid !== null && o?.pid !== undefined) out.pid = o.pid
  return out
}

/** The draft that says exactly what these settings say. `players`: how many players the analysis has. */
export function draftOf(settings: JobSettings | null | undefined, players: number): Draft {
  const s = settings
  const hit: Record<string, HitOverride> = {}
  for (const [frame, o] of Object.entries(s?.hit_overrides ?? {})) {
    const said = tidy(o)
    if (Object.keys(said).length) hit[frame] = said
  }
  return {
    rally: { ...(s?.rally_overrides ?? {}) },
    hit,
    hands: { ...(s?.handed ?? {}) },
    teams: [s?.team_names?.[0] ?? '', s?.team_names?.[1] ?? ''],
    players: Array.from({ length: players }, (_, k) => s?.player_names?.[k] ?? ''),
    scoreStart: [Number(s?.score_start?.[0] ?? 0), Number(s?.score_start?.[1] ?? 0)],
    scoreFinal: s?.score_final ? [String(s.score_final[0]), String(s.score_final[1])] : ['', ''],
    sequence: s?.score_sequence ?? '',
  }
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

export interface Changes {
  /** what to send: only the settings that changed, each one whole */
  changes: Corrections
  /** how many changes the results do not have yet */
  count: number
  /** the rallies and the hits among them (keys, frames) */
  rallies: Set<string>
  hits: Set<string>
  /** the racket hands among them */
  hands: number
  /** the names and the score among them */
  facts: number
}

/** What a draft changes to the settings it started from (`saved`: draftOf those settings). */
export function changesOf(draft: Draft, saved: Draft): Changes {
  const changes: Corrections = {}
  const rallies = new Set<string>()
  for (const key of new Set([...Object.keys(draft.rally), ...Object.keys(saved.rally)])) {
    if (draft.rally[key] !== saved.rally[key]) rallies.add(key)
  }
  if (rallies.size) changes.rally_overrides = { ...draft.rally }
  const hits = new Set<string>()
  for (const frame of new Set([...Object.keys(draft.hit), ...Object.keys(saved.hit)])) {
    if (!same(tidy(draft.hit[frame]), tidy(saved.hit[frame]))) hits.add(frame)
  }
  if (hits.size) changes.hit_overrides = { ...draft.hit }
  let hands = 0
  for (const pid of new Set([...Object.keys(draft.hands), ...Object.keys(saved.hands)])) {
    if (draft.hands[pid] !== saved.hands[pid]) hands += 1
  }
  if (hands) changes.handed = { ...draft.hands }
  let facts = 0
  const teams = draft.teams.filter((name, k) => name.trim() !== saved.teams[k].trim()).length
  if (teams) changes.team_names = draft.teams.map((name) => name.trim())
  const names = draft.players.filter((name, k) => name.trim() !== (saved.players[k] ?? '').trim()).length
  if (names) changes.player_names = draft.players.map((name) => name.trim())
  facts += teams + names
  if (!same(draft.scoreStart, saved.scoreStart)) {
    changes.score_start = [
      Math.max(0, Math.round(draft.scoreStart[0] || 0)),
      Math.max(0, Math.round(draft.scoreStart[1] || 0)),
    ]
    facts += 1
  }
  if (!same(draft.scoreFinal, saved.scoreFinal)) {
    const [a, b] = draft.scoreFinal.map((v) => String(v).trim())
    // both numbers, or no final score at all
    changes.score_final =
      a !== '' && b !== '' ? [Math.max(0, Math.round(Number(a) || 0)), Math.max(0, Math.round(Number(b) || 0))] : null
    facts += 1
  }
  if (draft.sequence.trim() !== saved.sequence.trim()) {
    changes.score_sequence = draft.sequence.trim()
    facts += 1
  }
  return { changes, count: rallies.size + hits.size + hands + facts, rallies, hits, hands, facts }
}

/** Is something of rally `r` (its winner, one of its shots) waiting to be computed? */
export function waiting(r: RallyInfo, changed: Changes): boolean {
  return changed.rallies.has(r.key) || r.hits.some((h) => changed.hits.has(String(h.frame)))
}

/**
 * The draft kept in this browser for an analysis (a page closed before computing again), or the saved one.
 * What it says of rallies and hits the analysis no longer has is dropped.
 */
export function restoreDraft(key: string | undefined, saved: Draft, stats: Stats): Draft {
  if (!key) return saved
  try {
    const kept = JSON.parse(localStorage.getItem(key) ?? 'null') as Partial<Draft> | null
    if (!kept || typeof kept !== 'object') return saved
    const rallies = stats.events?.rallies ?? []
    const keys = new Set(rallies.map((r) => r.key))
    const frames = new Set(rallies.flatMap((r) => r.hits.map((h) => String(h.frame))))
    const draft: Draft = { ...saved, ...kept, rally: {}, hit: {}, hands: {} }
    for (const [k, v] of Object.entries(kept.rally ?? {})) if (keys.has(k) || k in saved.rally) draft.rally[k] = v
    for (const [k, v] of Object.entries(kept.hit ?? {})) if (frames.has(k) || k in saved.hit) draft.hit[k] = tidy(v)
    for (const [k, v] of Object.entries(kept.hands ?? {})) {
      if (Number(k) < saved.players.length && (v === 'left' || v === 'right')) draft.hands[k] = v
    }
    if (!Array.isArray(draft.players) || draft.players.length !== saved.players.length) draft.players = saved.players
    return draft
  } catch {
    return saved
  }
}

/** Keeps a draft that changes something in this browser; forgets it once the results have it. */
export function keepDraft(key: string | undefined, draft: Draft, changed: Changes): void {
  if (!key) return
  try {
    if (changed.count) localStorage.setItem(key, JSON.stringify(draft))
    else localStorage.removeItem(key)
  } catch {
    /* private browsing: the draft lives as long as the page */
  }
}

/** About how long computing the results again takes on this computer (s): measured when the last run came from
 *  the caches, otherwise from the length of the video (a 1 min 30 video: 10 s, an 8 min 30 one: 30 s). */
export function correctSeconds(stats: Stats): number {
  const timings = stats.timings
  if (timings?.from_cache && timings.analyse_s > 0) return Math.round(timings.analyse_s)
  return Math.round(6 + stats.duration_s / 20)
}
