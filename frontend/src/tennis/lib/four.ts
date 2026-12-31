// The four players of a padel match, two per pair; a pair is called after its two players.
import type { Hand, Settings } from './api'

export type Two = [string, string]
export type Four = [Two, Two]
/** the racket hand of each of the four, '' while nothing is said: the engine then takes them for right-handed */
export type HandSaid = '' | Hand
export type FourHands = [[HandSaid, HandSaid], [HandSaid, HandSaid]]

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

/** the hands as they were said, else those of the pairs, asked before each player's could be */
export const toHands = (said?: Pick<Settings, 'player_hands' | 'hands'> | null): FourHands =>
  (['A', 'B'] as const).map((side, k) =>
    [0, 1].map((n) => said?.player_hands?.[k]?.[n] || said?.hands?.[side] || ''),
  ) as FourHands

/** what one of the four is called: their name, else their pair and place in it (A1, A2, B1, B2) */
export const personName = (person: { name: string }, p: number) => person.name || `${'AB'[p >> 1]}${(p % 2) + 1}`

/** as the server takes them */
export const fromFour = (four: Four) => ({
  names: four.map(pairName) as Two,
  players: four.map((two) => two.map((name) => name.trim())),
})
