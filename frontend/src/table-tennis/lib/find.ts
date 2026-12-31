// The table looked for by the server along the video, a picture per request so that the page says how far it is. Which
// picture shows it best is the server's word (table_search.py); nothing is settled here, the user confirms.
import { ref } from 'vue'
import { api, type FoundTable, type TableSearch } from './api'

/** where the search stands: `off` when the corners are the user's (placed, confirmed, or saved before) */
export type Search = 'off' | 'searching' | 'found' | 'none' | 'failed'

/** `find`: another sport's court, looked for in the same way */
export function useTableSearch(id: () => string, onFound: (table: FoundTable) => void, find = api.findTable) {
  const state = ref<Search>('off')
  const at = ref(1)
  const of = ref(8) // the server's first answer says it
  /** whether something else can be proposed */
  const more = ref(false)
  let from = 0
  let last: TableSearch | null = null
  let refused: number[] = []
  let running: AbortController | null = null

  function stop() {
    running?.abort()
    running = null
    state.value = 'off'
  }
  /** from the picture shown, then all along the video */
  function start(t: number) {
    from = t
    last = null
    refused = []
    at.value = 1
    return look()
  }
  /** something else than what was proposed */
  function next() {
    if (last && last.best !== null) refused.push(last.best)
    return look()
  }
  async function look() {
    stop()
    const mine = (running = new AbortController())
    state.value = 'searching'
    try {
      do {
        const got: TableSearch = await find(id(), { start: from, ...last, refused }, mine.signal)
        if (mine.signal.aborted) return
        last = got
        of.value = got.of
        at.value = Math.min(got.looked + 1, got.of)
      } while (!last.done)
      more.value = last.more
      if (last.best !== null) onFound(last.seen[last.best])
      state.value = last.best === null ? 'none' : 'found'
    } catch {
      // no model on this server, no network: the corners are placed by hand
      if (!mine.signal.aborted) state.value = 'failed'
    }
  }
  return { state, at, of, more, start, next, stop }
}
