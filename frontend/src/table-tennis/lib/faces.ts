// Who plays at which end at the start: the two players found by the server around the table confirmed, under which the
// names are written. They are shown at once, often one of them from behind, then each in a picture where the face is
// seen. Nothing found, or a user who would rather not: the question is asked in words.
import { ref } from 'vue'
import { api, type PlayerSearch, type PlayersSeen } from './api'

/** `waiting`: for the table; `none`: not found, `off`: the user would rather answer in words */
export type FacesState = 'waiting' | 'searching' | 'found' | 'none' | 'off'

/** `find`: another sport's players, looked for in the same way */
export function useFaces(id: () => string, onFound: () => void, find = api.findPlayers) {
  const state = ref<FacesState>('waiting')
  /** kept while others are looked for, so that the page does not jump */
  const seen = ref<PlayersSeen | null>(null)
  /** the players are shown, and pictures of their faces are looked for */
  const turning = ref(false)
  let where: Omit<PlayerSearch, 'refused'> | null = null
  let refused: number[] = []
  let running: AbortController | null = null

  function stop() {
    running?.abort()
    running = null
    turning.value = false
  }
  /** no table any more */
  function wait() {
    stop()
    seen.value = null
    where = null
    if (state.value !== 'off') state.value = 'waiting'
  }
  function start(at: Omit<PlayerSearch, 'refused'>) {
    where = at
    refused = []
    if (state.value !== 'off') void look()
  }
  /** another picture than the one shown */
  function next() {
    if (seen.value) refused.push(seen.value.t, ...seen.value.players.map((p) => p.t))
    void look()
  }
  function without() {
    stop()
    state.value = 'off'
  }
  function again() {
    state.value = 'waiting'
    seen.value = null
    refused = []
    if (where) void look()
  }
  async function look() {
    if (!where) return
    stop()
    const mine = (running = new AbortController())
    state.value = 'searching'
    try {
      const { found } = await find(id(), { ...where, refused }, mine.signal)
      if (mine.signal.aborted) return
      seen.value = found
      state.value = found ? 'found' : 'none'
      if (!found) return
      onFound()
      turning.value = true
      const { found: faces } = await find(id(), { ...where, refused, found_t: found.t }, mine.signal)
      if (faces && !mine.signal.aborted) seen.value = faces
    } catch {
      // no model on this server, no network: the question is asked in words, unless the players are already shown
      if (!mine.signal.aborted && state.value === 'searching') state.value = 'none'
    } finally {
      if (!mine.signal.aborted) turning.value = false
    }
  }
  return { state, seen, turning, wait, start, next, without, again, stop }
}
