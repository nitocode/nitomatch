/**
 * The first names of the players page across a recalculation. The players found are numbered again each time
 * (A1, A2... in their order): a number is not a person. A first name saved is the analysis's own afterwards; one
 * typed and not saved yet follows the player's pictures (their pieces of track), never the number.
 */

/** a player found, as far as naming goes: the pieces of track of their pictures */
export interface Pictured {
  id: string
  name: string | null
  views: { camera: string; track: number; piece: number | null }[]
}

export interface Placed {
  /** player id -> the first name shown in their field */
  names: Record<string, string>
  /** player id -> the first name the analysis gave (what a field is compared with to know it is not saved) */
  given: Record<string, string>
  /** first names typed and not saved whose pictures no player has any more */
  lost: string[]
}

const pieceOf = (v: Pictured['views'][number]) => `${v.camera}:${v.track}:${v.piece}`

/**
 * The names of the players found `after`: the analysis's, and each first name typed on a player of `before` and
 * not saved (`typed` differs from `given`) on the player now holding most of its pictures.
 */
export function placeNames(
  before: Pictured[] | null,
  after: Pictured[],
  typed: Record<string, string>,
  given: Record<string, string>,
): Placed {
  const unsaved = (before || [])
    .filter((p) => (typed[p.id] ?? '') !== (given[p.id] ?? ''))
    .map((p) => ({ name: typed[p.id] ?? '', pieces: new Set(p.views.map(pieceOf)) }))
  const names: Record<string, string> = {}
  const now: Record<string, string> = {}
  for (const p of after) names[p.id] = now[p.id] = p.name || ''
  const lost: string[] = []
  for (const u of unsaved) {
    let best: Pictured | null = null
    let most = 0
    for (const p of after) {
      const shared = p.views.filter((v) => u.pieces.has(pieceOf(v))).length
      if (shared > most) [best, most] = [p, shared]
    }
    if (best) names[best.id] = u.name
    else if (u.name.trim()) lost.push(u.name.trim())
  }
  return { names, given: now, lost }
}
