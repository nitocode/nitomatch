// The four players of a padel match, two per pair; a pair is called after its two players.
export type Two = [string, string]
export type Four = [Two, Two]

export const pairName = (two: Two) =>
  two
    .map((name) => name.trim())
    .filter(Boolean)
    .join(' / ')

/** the four as they were named, else from what the pairs were called before they could be */
export function toFour(players?: string[][] | null, names?: string[] | null): Four {
  return [0, 1].map((side) => {
    const [first = '', ...others] = players?.[side] ?? (names?.[side] ?? '').split(' / ')
    return [first, others.join(' / ')]
  }) as Four
}

/** as the server takes them */
export const fromFour = (four: Four) => ({
  names: four.map(pairName) as Two,
  players: four.map((two) => two.map((name) => name.trim())),
})
