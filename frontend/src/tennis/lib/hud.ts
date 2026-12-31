// The HUD of a padel video: table tennis's settings (table-tennis/lib/hud.ts), with padel's defaults and words. The same
// defaults as the engine that draws it (backend/nitomatch/sports/padel/hud.py, DEFAULTS).
import { defaultHud, GROUPS, PRESETS, type HudKit } from '../../table-tennis/lib/hud'

/** pair A, pair B */
const COLORS: [string, string] = ['#c8f03c', '#4fd8ff']
/** what the ready-made HUDs show of the players: nothing, unless said here */
const PLAYERS: Record<string, { halo?: boolean; tags?: boolean; energy?: boolean }> = {
  full: { halo: true, tags: true, energy: true },
  clean: { halo: true },
  tv: { tags: true },
  coaching: { halo: true, tags: true, energy: true },
}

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
    halo: true,
    tags: true,
    energy: true,
    tags_pos: 'below',
  }),
  // the engine does not read the spin in padel, and names the strokes: a volley, a bandeja, off the glass
  groups: [
    ...GROUPS.map((g) => ({ ...g, items: g.items.filter((k) => k !== 'spin') })),
    { master: 'halo', items: [], scene: 'rally' },
    { master: 'tags', items: ['energy'], scene: 'rally' },
  ],
  presets: PRESETS.map((p) => ({
    ...p,
    look: {
      ...p.look,
      spin: false,
      kind: p.key === 'full' || !!p.look.kind,
      halo: false,
      tags: false,
      energy: false,
      ...PLAYERS[p.key],
    },
  })),
}
