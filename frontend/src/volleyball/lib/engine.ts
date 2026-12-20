/**
 * The two versions of the volleyball analysis, each shown as a sport of its own with the same screens: vB ours
 * (the default), vA bokc's tracker and ball model (backend/nitomatch/sports/volleyball/bokc.py). A match keeps
 * the version it was created with; its list and its "new match" page are those of its version.
 */
import type { RouteLocationNormalizedLoaded } from 'vue-router'
import type { SportId } from '../../lib/sports'

export type Engine = 'vb' | 'va'

export const HOME: Record<Engine, string> = { vb: 'volleyball-home', va: 'volleyball-va-home' }
export const NEW: Record<Engine, string> = { vb: 'volleyball-new', va: 'volleyball-va-new' }
export const SPORT: Record<Engine, SportId> = { vb: 'volleyball', va: 'volleyball_va' }

/** the version a list or a "new match" page is for, from its route */
export const engineOf = (route: RouteLocationNormalizedLoaded): Engine => (route.meta.engine === 'va' ? 'va' : 'vb')
