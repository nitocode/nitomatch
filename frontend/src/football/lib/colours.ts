/** The shirt colours the match file knows: the value written in match.yaml and the colour shown. Their label is
 * `football.colour.<key>` (the key: the value with its space turned into an underscore). */
export const COLOURS: [value: string, hex: string][] = [
  ['white', '#f5f5f5'],
  ['black', '#1a1a1a'],
  ['grey', '#8a8a8a'],
  ['red', '#d03b3b'],
  ['blue', '#2a5bd6'],
  ['sky blue', '#7ab4ea'],
  ['turquoise', '#94c6d3'],
  ['navy', '#1c2a5e'],
  ['yellow', '#f0d528'],
  ['fluo yellow', '#dcff28'],
  ['green', '#1f9a4c'],
  ['orange', '#f2822a'],
  ['purple', '#7a3a9e'],
  ['pink', '#ef7bb0'],
]

export const colourKey = (value: string): string => value.replace(/ /g, '_')
export const swatch = (value: string | null | undefined): string | undefined => COLOURS.find(([v]) => v === value)?.[1]
export const isKnownColour = (value: string | null | undefined): boolean => COLOURS.some(([v]) => v === value)
export const GOALKEEPERS = ['rotating', 'fixed', 'none'] as const
