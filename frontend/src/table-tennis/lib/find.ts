// The table looked for by the server (find_table.py) in several pictures of the video, and the one that shows it best
// proposed: a player often hides a corner, or an edge is lost in the light of the moment. Nothing is settled here, the
// user confirms.
import { ref } from 'vue'
import { api, type FoundTable, type Point } from './api'

/** where the search stands: `off` when the corners are the user's (placed, confirmed, or saved before) */
export type Search = 'off' | 'searching' | 'found' | 'none' | 'failed'
/** a table found in the picture at `t` */
export type Seen = FoundTable & { found: true; t: number }

/** the pictures looked at after the one shown, as shares of the video: each far from those before */
const SHARES = [0.5, 0.25, 0.75, 0.12, 0.62, 0.37, 0.87]
/** how far apart the corners of one table may be from a picture to another, as a share of its longest side */
const SAME = 0.05
/** each side seen this far along: no need to look for a better picture */
const CLEAR = 0.9

const apart = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1])
export function sameTable(a: Point[], b: Point[]) {
  const side = Math.max(...a.map((p, k) => apart(p, a[(k + 1) % 4])))
  return a.every((p) => Math.min(...b.map((q) => apart(p, q))) < SAME * side)
}

/** The picture to propose: of the table found in the most pictures (the next one can be all there is to see when a
 *  player hides ours), the one where its edges are seen best. `clear`: no other picture is needed. Those refused by the
 *  user come back only when there is nothing else. */
export function best(seen: Seen[], refused: Seen[] = []): { table: Seen; clear: boolean } | null {
  const left = seen.filter((s) => !refused.includes(s))
  const others = left.filter((s) => !refused.some((r) => sameTable(s.corners, r.corners)))
  const among = others.length ? others : left
  const times = (s: Seen) => among.filter((o) => sameTable(s.corners, o.corners)).length
  const [table] = [...among].sort((a, b) => times(b) - times(a) || b.edges - a.edges)
  return table ? { table, clear: table.edges >= CLEAR && times(table) > 1 } : null
}

export function useTableSearch(id: () => string, onFound: (table: Seen) => void) {
  const state = ref<Search>('off')
  const at = ref(0)
  const of = ref(0)
  /** whether something else can be proposed */
  const more = ref(false)
  let times: number[] = []
  let seen: Seen[] = []
  let refused: Seen[] = []
  let shown: Seen | null = null
  let running: AbortController | null = null

  function stop() {
    running?.abort()
    running = null
    state.value = 'off'
  }
  /** from the picture shown, then all along the video */
  function start(t: number, duration: number) {
    times = [t, ...SHARES.map((s) => s * duration)]
    seen = []
    refused = []
    at.value = 0
    of.value = times.length
    return look()
  }
  /** something else than what was proposed */
  function next() {
    if (shown) refused.push(shown)
    return look()
  }
  async function look() {
    stop()
    const mine = (running = new AbortController())
    state.value = 'searching'
    try {
      while (at.value < times.length && !best(seen, refused)?.clear) {
        const t = times[at.value++]
        const got = await api.findTable(id(), t, mine.signal)
        if (mine.signal.aborted) return
        if (got.found) seen.push({ ...got, t })
      }
      shown = best(seen, refused)?.table ?? null
      more.value = at.value < times.length || seen.length > refused.length + 1
      if (shown) onFound(shown)
      state.value = shown ? 'found' : 'none'
    } catch {
      // no model on this server, no network: the corners are placed by hand
      if (!mine.signal.aborted) state.value = 'failed'
    }
  }
  return { state, at, of, more, start, next, stop }
}
