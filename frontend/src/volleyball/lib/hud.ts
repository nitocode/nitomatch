// The volleyball HUD as the designer shows it: its defaults (the server's, hud.OPTIONS), the elements grouped
// (a layer, then its details), ready-made looks. The palettes are badminton's (one club, one set of colours).
import { api, type HudLook, type HudTheme, type RenderOptions } from './api'

export { PALETTES } from '../../lib/hud'

export const THEMES: HudTheme[] = ['esport', 'broadcast', 'minimal']

/** Same defaults as the server's hud.OPTIONS. */
export function defaultLook(lang: 'fr' | 'en' = 'fr'): HudLook {
  return {
    lang,
    score: true,
    court: true,
    players: true,
    names: true,
    ball_trail: true,
    arrows: false,
    touches: true,
    speed: true,
    titles: true,
    sets: true,
    serving: true,
    rings: true,
    numbers: true,
    trail: true,
    plan_players: true,
    plan_ball: true,
    scale: 1,
    opacity: 1,
    score_pos: 'TL',
    plan_pos: 'BR',
    logo_pos: 'TR',
    theme: 'esport',
    accent: '#4fd8ff',
    panel: '#0e1822',
    text: '#f5f5f5',
    ball_color: '#ffdc3c',
    team_colors: ['', ''],
    club_name: '',
    logo: '',
  }
}

/** A HUD saved by an older version, or a template, with the fields it lacks. */
export function withDefaults(look: Partial<HudLook> | null | undefined, lang: 'fr' | 'en' = 'fr'): HudLook {
  const out = { ...defaultLook(lang), ...(look ?? {}) } as HudLook
  if (!Array.isArray(out.team_colors) || out.team_colors.length !== 2) out.team_colors = ['', '']
  return out
}

export type Switch = keyof Pick<
  RenderOptions,
  | 'score'
  | 'sets'
  | 'serving'
  | 'players'
  | 'rings'
  | 'names'
  | 'numbers'
  | 'ball_trail'
  | 'trail'
  | 'court'
  | 'plan_players'
  | 'plan_ball'
  | 'arrows'
  | 'touches'
  | 'speed'
  | 'titles'
>

/** The elements as the designer groups them: a layer, then its details. */
export const GROUPS: { key: Switch; items: Switch[] }[] = [
  { key: 'score', items: ['sets', 'serving'] },
  { key: 'players', items: ['rings', 'names', 'numbers'] },
  { key: 'ball_trail', items: ['trail'] },
  { key: 'court', items: ['plan_players', 'plan_ball', 'arrows'] },
  { key: 'touches', items: ['speed'] },
  { key: 'titles', items: [] },
]

const ALL: Switch[] = GROUPS.flatMap((g) => [g.key, ...g.items])
const ALL_OFF = Object.fromEntries(ALL.map((k) => [k, false])) as Record<Switch, boolean>
const ALL_ON = Object.fromEntries(ALL.map((k) => [k, true])) as Record<Switch, boolean>

/** Ready-made looks: what is shown and the style; the colours, the club and the language stay. */
export const PRESETS: { key: string; apply: () => Partial<HudLook> }[] = [
  { key: 'full', apply: () => ({ ...ALL_ON, theme: 'esport', opacity: 1 }) },
  { key: 'score', apply: () => ({ ...ALL_OFF, score: true, sets: true, serving: true, titles: true }) },
  {
    key: 'clean',
    apply: () => ({
      ...ALL_OFF,
      theme: 'minimal',
      opacity: 0.85,
      score: true,
      sets: true,
      serving: true,
      players: true,
      numbers: true,
      ball_trail: true,
      trail: true,
    }),
  },
  {
    key: 'tv',
    apply: () => ({
      ...ALL_OFF,
      theme: 'broadcast',
      opacity: 1,
      score: true,
      sets: true,
      serving: true,
      players: true,
      names: true,
      numbers: true,
      touches: true,
      speed: true,
      titles: true,
    }),
  },
  {
    key: 'coaching',
    apply: () => ({ ...ALL_ON, theme: 'esport', opacity: 1, titles: false }),
  },
]

/** The last HUD saved on this browser: where a match with no HUD of its own starts. */
export const LAST_LOOK = 'nitomatch.volleyball.hud'

/** A match's HUD: its own, else the last one saved on this browser (in the language asked), else the defaults. */
export async function lookOf(match: string, lang: 'fr' | 'en'): Promise<{ saved: boolean; look: HudLook }> {
  const kept = await api.hud(match)
  if (kept.saved) return { saved: true, look: withDefaults(kept.hud, lang) }
  try {
    const last = JSON.parse(localStorage.getItem(LAST_LOOK) || 'null')
    if (last) return { saved: false, look: withDefaults({ ...last, lang }, lang) }
  } catch {
    /* nothing kept */
  }
  return { saved: false, look: withDefaults({ ...kept.hud, lang }, lang) }
}
