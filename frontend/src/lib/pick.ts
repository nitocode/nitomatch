// Players step: the user points at the right person when the automatic pick took somebody else
// (a spectator behind a baseline, an umpire by the net...). The boxes shown go to the analysis as
// `player_boxes`, which then starts from those very people.
import type { PreviewPerson, PreviewPlayer } from './api'

export type Box = [number, number, number, number]

export function iou(a: Box, b: Box): number {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))
  const inter = w * h
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return union > 0 ? inter / union : 0
}

/** The people who could be players and are not: those a click can make a player. */
export function others(people: PreviewPerson[], players: PreviewPlayer[]): PreviewPerson[] {
  return people.filter((p) => p.side !== null && !players.some((q) => iou(q.bbox, p.bbox) > 0.5))
}

const centre = (b: Box) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]

/** `person` becomes a player of its side, in place of `selected` (a pid of that side) or else
 * of the player of that side nearest to them on the picture. The slot (name, colour) stays. */
export function replace(players: PreviewPlayer[], person: PreviewPerson, selected: number | null): PreviewPlayer[] {
  const side = person.side
  if (side === null) return players
  const mine = players.filter((p) => p.side === side)
  if (!mine.length) return players
  const [x, y] = centre(person.bbox)
  const dist = (p: PreviewPlayer) => Math.hypot(centre(p.bbox)[0] - x, centre(p.bbox)[1] - y)
  const target = mine.find((p) => p.pid === selected) ?? [...mine].sort((a, b) => dist(a) - dist(b))[0]
  return players.map((p) =>
    p.pid === target.pid ? { ...p, bbox: person.bbox, court: person.court, conf: person.conf } : p,
  )
}

/** Boxes chosen earlier (a draft, the settings of an earlier run) put back on the people found
 * again on the same frame; the players as found when one of them is not there any more. */
export function restore(players: PreviewPlayer[], people: PreviewPerson[], boxes: Box[]): PreviewPlayer[] {
  if (boxes.length !== players.length) return players
  const found = boxes.map((b) => people.find((p) => iou(p.bbox, b) > 0.5))
  if (found.some((p, k) => !p || p.side !== players[k].side)) return players
  return players.map((p, k) => ({ ...p, bbox: found[k]!.bbox, court: found[k]!.court, conf: found[k]!.conf }))
}
