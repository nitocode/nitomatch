// The HUD of a padel video: table tennis's settings (table-tennis/lib/hud.ts), with padel's defaults and words. The same
// defaults as the engine that draws it (backend/nitomatch/sports/padel/hud.py, DEFAULTS).
import { defaultHud, GROUPS, PRESETS, type HudKit } from '../../table-tennis/lib/hud'

/** pair A, pair B */
const COLORS: [string, string] = ['#c8f03c', '#4fd8ff']

export const PADEL_HUD: HudKit = {
  words: 'tennis.padel.hud',
  defaults: (lang = 'fr') => ({
    ...defaultHud(lang),
    accent: '#c8f03c',
    colors: [...COLORS],
    corner: 'TR',
    logo_pos: 'TL',
    kind: true,
    spin: false,
  }),
  // the engine does not read the spin in padel, and names the strokes: a volley, a bandeja, off the glass
  groups: GROUPS.map((g) => ({ ...g, items: g.items.filter((k) => k !== 'spin') })),
  presets: PRESETS.map((p) => ({ ...p, look: { ...p.look, spin: false, kind: p.key === 'full' || !!p.look.kind } })),
}
