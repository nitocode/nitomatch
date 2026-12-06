import type { HudSettings, Mode } from './api'

/** Same defaults as backend hud.HudOptions. */
export function defaultHud(lang: 'fr' | 'en' = 'fr'): HudSettings {
  return {
    lang,
    theme: 'esport',
    accent: '#4fd8ff',
    panel: '#0e1822',
    text: '#f5f5f5',
    shuttle_color: '#dcff5a',
    opacity: 0.8,
    scale: 1,
    color_by: 'player',
    player_colors: [],
    team_colors: ['#4fd8ff', '#ffb547'],
    show_labels: true,
    show_rings: true,
    show_trails: true,
    show_skeleton: false,
    show_map: true,
    show_cards: true,
    show_topbar: true,
    show_shuttle: false,
    show_events: true,
    show_3d: false,
    show_rally_time: true,
    show_shot_count: true,
    show_shuttle_panel: true,
    show_score: true,
    show_energy: true,
    show_card_stats: true,
    show_shot_labels: true,
    show_shot_speed: true,
    show_landing: true,
    show_smash_radar: true,
    show_banner: true,
    show_reason: true,
    show_formation: true,
    show_rally_path: true,
    topbar_pos: 'left',
    map_pos: 'auto',
    cards_pos: 'auto',
    club_name: '',
    logo: '',
    logo_pos: 'TR',
  }
}

/** Fills the fields missing from a HUD saved by an older version. */
export function withDefaults(h: Partial<HudSettings> | null | undefined, lang: 'fr' | 'en' = 'fr'): HudSettings {
  const d = defaultHud(lang)
  const out = { ...d, ...(h ?? {}) } as HudSettings
  if (!Array.isArray(out.team_colors) || out.team_colors.length !== 2) out.team_colors = d.team_colors
  if (!Array.isArray(out.player_colors)) out.player_colors = []
  return out
}

const DEFAULT_PLAYER_COLORS: Record<Mode, string[]> = {
  doubles: ['#4fd8ff', '#5cf2a6', '#b48cff', '#ffb547'],
  singles: ['#4fd8ff', '#ffb547'],
}

function mixHex(a: string, b: string, t: number): string {
  const pa = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16))
  const pb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16))
  return (
    '#' +
    pa
      .map((v, k) =>
        Math.round(v * (1 - t) + pb[k] * t)
          .toString(16)
          .padStart(2, '0'),
      )
      .join('')
  )
}

/** Colour of every player slot (side A first), as the backend computes it. */
export function playerColors(h: HudSettings, mode: Mode): string[] {
  const pps = mode === 'singles' ? 1 : 2
  const defaults = DEFAULT_PLAYER_COLORS[mode]
  if (h.color_by === 'team') {
    const out: string[] = []
    for (const side of [0, 1]) {
      const base = h.team_colors[side] ?? defaults[side * pps]
      out.push(base)
      if (pps === 2) out.push(mixHex(base, '#ffffff', 0.45))
    }
    return out
  }
  return defaults.map((d, k) => h.player_colors[k] ?? d)
}

export type ElementKey = keyof Pick<
  HudSettings,
  | 'show_topbar'
  | 'show_rally_time'
  | 'show_shot_count'
  | 'show_shuttle_panel'
  | 'show_score'
  | 'show_labels'
  | 'show_energy'
  | 'show_rings'
  | 'show_trails'
  | 'show_skeleton'
  | 'show_cards'
  | 'show_card_stats'
  | 'show_shuttle'
  | 'show_3d'
  | 'show_shot_speed'
  | 'show_events'
  | 'show_shot_labels'
  | 'show_landing'
  | 'show_smash_radar'
  | 'show_banner'
  | 'show_reason'
  | 'show_map'
  | 'show_formation'
  | 'show_rally_path'
>

/** Elements grouped as in the designer: a master switch, then its details. */
export const ELEMENT_GROUPS: { key: string; master: ElementKey; items: ElementKey[] }[] = [
  {
    key: 'topbar',
    master: 'show_topbar',
    items: ['show_score', 'show_rally_time', 'show_shot_count', 'show_shuttle_panel'],
  },
  { key: 'players', master: 'show_labels', items: ['show_energy', 'show_rings', 'show_trails', 'show_skeleton'] },
  { key: 'cards', master: 'show_cards', items: ['show_card_stats'] },
  { key: 'shuttle', master: 'show_shuttle', items: ['show_3d', 'show_shot_speed'] },
  {
    key: 'events',
    master: 'show_events',
    items: ['show_shot_labels', 'show_landing', 'show_smash_radar', 'show_banner', 'show_reason'],
  },
  { key: 'map', master: 'show_map', items: ['show_rally_path', 'show_formation'] },
]

const ALL_OFF = Object.fromEntries(
  ELEMENT_GROUPS.flatMap((g) => [g.master, ...g.items]).map((k) => [k, false]),
) as Record<ElementKey, boolean>

/** Ready-made HUDs: style + elements. Colours, club and language are kept. */
export const PRESETS: { key: string; apply: (h: HudSettings) => Partial<HudSettings> }[] = [
  {
    key: 'full',
    apply: () => {
      const d = defaultHud()
      return Object.fromEntries(Object.keys(ALL_OFF).map((k) => [k, d[k as ElementKey]]))
    },
  },
  {
    key: 'score',
    apply: () => ({ ...ALL_OFF, show_topbar: true, show_score: true, show_events: true, show_banner: true }),
  },
  {
    key: 'clean',
    apply: () => ({
      ...ALL_OFF,
      theme: 'minimal',
      opacity: 0.6,
      show_topbar: true,
      show_score: true,
      show_rally_time: true,
      show_labels: true,
      show_rings: true,
      show_events: true,
      show_banner: true,
    }),
  },
  {
    key: 'tv',
    apply: () => ({
      ...ALL_OFF,
      theme: 'broadcast',
      opacity: 0.88,
      topbar_pos: 'center',
      show_topbar: true,
      show_score: true,
      show_shot_count: true,
      show_shuttle_panel: true,
      show_shot_speed: true,
      show_labels: true,
      show_events: true,
      show_shot_labels: true,
      show_landing: true,
      show_smash_radar: true,
      show_banner: true,
      show_reason: true,
      show_map: true,
      show_rally_path: true,
    }),
  },
  {
    key: 'coaching',
    apply: () => {
      const d = defaultHud()
      return {
        ...Object.fromEntries(Object.keys(ALL_OFF).map((k) => [k, d[k as ElementKey]])),
        show_skeleton: true,
        show_energy: false,
        theme: 'esport',
      }
    },
  },
]

/** Colour themes (accent / panel / text) as a starting point for a club. */
export const PALETTES: { key: string; accent: string; panel: string; text: string }[] = [
  { key: 'neon', accent: '#4fd8ff', panel: '#0e1822', text: '#f5f5f5' },
  { key: 'red', accent: '#e63946', panel: '#14161c', text: '#ffffff' },
  { key: 'gold', accent: '#f4b400', panel: '#121212', text: '#fff8e7' },
  { key: 'green', accent: '#2ecc71', panel: '#0d1f17', text: '#f0fff4' },
  { key: 'violet', accent: '#a78bfa', panel: '#16112a', text: '#f5f3ff' },
  { key: 'light', accent: '#1d4ed8', panel: '#f4f6fa', text: '#0f172a' },
]
