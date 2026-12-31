// The HUD of a table tennis video: what it shows, how it looks and where, with the ready-made looks. The same settings,
// and the same defaults, as the engine that draws it (backend/nitomatch/sports/table_tennis/hud.py, DEFAULTS).

export type Lang = 'fr' | 'en'
export type Corner = 'TL' | 'TR' | 'BL' | 'BR'
export type Theme = 'broadcast' | 'esport' | 'minimal'
export type Scene = 'rally' | 'point'
export const CORNERS: Corner[] = ['TL', 'TR', 'BL', 'BR']
export const THEMES: Theme[] = ['broadcast', 'esport', 'minimal']

/** player A, player B: the colours of the interface, and of the video unless others are chosen */
export const COLORS: [string, string] = ['#4fd8ff', '#ffb547']

export interface HudOptions {
  lang: Lang
  theme: Theme
  accent: string
  panel: string
  text: string
  /** the panels' */
  opacity: number
  scale: number
  colors: [string, string]
  /** the trail's; '': the colour of the player who hit the ball last */
  ball_color: string
  scoreboard: boolean
  games: boolean
  server: boolean
  corner: Corner
  strip: boolean
  rally_no: boolean
  strokes: boolean
  seconds: boolean
  fastest: boolean
  strip_pos: 'top' | 'bottom'
  trail: boolean
  bounces: boolean
  shots: boolean
  speed: boolean
  spin: boolean
  kind: boolean
  landings: boolean
  landings_pos: Corner
  ending: boolean
  how: boolean
  length: boolean
  /** padel only: a ring under each player; each one's name with their energy, at the feet or over the head */
  halo?: boolean
  tags?: boolean
  energy?: boolean
  tags_pos?: 'below' | 'above'
  club_name: string
  logo: string
  logo_pos: Corner
}
type Saved = Partial<Omit<HudOptions, 'colors'>> & { colors?: string[] | null; summary?: boolean }

export function defaultHud(lang: Lang = 'fr'): HudOptions {
  return {
    lang,
    theme: 'broadcast',
    accent: '#4fd8ff',
    panel: '#0e1822',
    text: '#f5f5f5',
    opacity: 0.8,
    scale: 1,
    colors: [...COLORS],
    ball_color: '',
    scoreboard: true,
    games: true,
    server: true,
    corner: 'TL',
    strip: true,
    rally_no: true,
    strokes: true,
    seconds: true,
    fastest: true,
    strip_pos: 'top',
    trail: true,
    bounces: true,
    shots: true,
    speed: true,
    spin: true,
    kind: false,
    landings: true,
    landings_pos: 'BR',
    ending: true,
    how: true,
    length: true,
    club_name: '',
    logo: '',
    logo_pos: 'TR',
  }
}

/** The settings kept with a match or a template: what an older version did not know takes its default. */
export function withDefaults(saved: Saved | null | undefined, lang: Lang = 'fr', defaults = defaultHud): HudOptions {
  const out = defaults(lang)
  // one switch for the three, before each had its own
  if (saved?.summary === false) Object.assign(out, { strip: false, landings: false, ending: false })
  for (const [k, v] of Object.entries(saved ?? {})) if (k in out && v != null) Object.assign(out, { [k]: v })
  out.colors = out.colors?.length === 2 ? [...out.colors] : defaults(lang).colors
  return out
}

type Switch = {
  [K in keyof HudOptions]-?: NonNullable<HudOptions[K]> extends boolean ? K : never
}[keyof HudOptions]

/** What can be shown, as the designer lists it: a block, its details, and the moment where it is seen. */
export const GROUPS: { master: Switch; items: Switch[]; scene: Scene }[] = [
  { master: 'scoreboard', items: ['games', 'server'], scene: 'rally' },
  { master: 'strip', items: ['rally_no', 'strokes', 'seconds', 'fastest'], scene: 'rally' },
  { master: 'shots', items: ['speed', 'spin', 'kind'], scene: 'rally' },
  { master: 'trail', items: [], scene: 'rally' },
  { master: 'bounces', items: [], scene: 'rally' },
  { master: 'landings', items: [], scene: 'rally' },
  { master: 'ending', items: ['how', 'length'], scene: 'point' },
]

const every = (on: boolean) =>
  Object.fromEntries(GROUPS.flatMap((g) => [g.master, ...g.items]).map((k) => [k, on])) as Record<Switch, boolean>

/** Ready-made HUDs: the theme and what is shown. The colours, the places, the club and the language are kept. */
export const PRESETS: { key: string; look: Partial<HudOptions> }[] = [
  { key: 'full', look: { ...every(true), theme: 'broadcast', opacity: 0.8, kind: false } },
  {
    key: 'score',
    look: {
      ...every(false),
      theme: 'broadcast',
      opacity: 0.8,
      scoreboard: true,
      games: true,
      server: true,
      ending: true,
    },
  },
  {
    key: 'clean',
    look: {
      ...every(false),
      theme: 'minimal',
      opacity: 0.6,
      scoreboard: true,
      games: true,
      server: true,
      trail: true,
      shots: true,
      speed: true,
      ending: true,
      how: true,
    },
  },
  {
    key: 'tv',
    look: { ...every(true), theme: 'broadcast', opacity: 0.9, strip: false, landings: false, kind: false },
  },
  { key: 'coaching', look: { ...every(true), theme: 'esport', opacity: 0.8 } },
]
/** the ready-made HUD these settings are, if any */
export const presetOf = (hud: HudOptions, presets = PRESETS) =>
  presets.find((p) => Object.entries(p.look).every(([k, v]) => hud[k as keyof HudOptions] === v))?.key

/** Colours to start from: accent, panels, text. */
export const PALETTES: { key: string; accent: string; panel: string; text: string }[] = [
  { key: 'neon', accent: '#4fd8ff', panel: '#0e1822', text: '#f5f5f5' },
  { key: 'red', accent: '#e63946', panel: '#14161c', text: '#ffffff' },
  { key: 'gold', accent: '#f4b400', panel: '#121212', text: '#fff8e7' },
  { key: 'green', accent: '#2ecc71', panel: '#0d1f17', text: '#f0fff4' },
  { key: 'violet', accent: '#a78bfa', panel: '#16112a', text: '#f5f3ff' },
  { key: 'light', accent: '#1d4ed8', panel: '#f4f6fa', text: '#0f172a' },
]

/** What the designer needs to know of a sport whose HUD is this one: `words`, where its own texts are when they differ. */
export interface HudKit {
  words?: string
  defaults: (lang?: Lang) => HudOptions
  groups: typeof GROUPS
  presets: typeof PRESETS
}
export const TABLE_HUD: HudKit = { defaults: defaultHud, groups: GROUPS, presets: PRESETS }

export interface HudTemplate {
  name: string
  hud: Saved
}
/** Where the designer keeps the HUDs saved by name, and the logos when it takes some. */
export interface HudStore {
  templates: () => Promise<HudTemplate[]>
  save: (name: string, hud: HudOptions) => Promise<HudTemplate[]>
  remove: (name: string) => Promise<HudTemplate[]>
  logo?: { send: (file: File) => Promise<string>; url: (id: string) => string }
}
