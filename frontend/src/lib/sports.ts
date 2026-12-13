/**
 * Sports NitoMatch knows about. Badminton and five-a-side football have an analysis engine
 * today; the others are listed (greyed out) so the site shows where the project is going.
 * Adding a sport means adding its engine on the backend and its screens here: see
 * docs/architecture.md.
 */
export type SportId =
  'badminton' | 'football' | 'goalkeeper' | 'tennis' | 'padel' | 'squash' | 'table_tennis' | 'volleyball'

export interface Sport {
  id: SportId
  status: 'available' | 'planned'
  /** route of the analysis app for this sport */
  route?: string
  /** players per side */
  formats: string
  /** what is tracked besides the players */
  object: 'shuttle' | 'ball'
}

export type AvailableSport = Sport & { route: string }

/** the sport whose app was opened last on this browser: where "Open the app" goes */
const LAST_KEY = 'nitomatch.sport'
export function rememberSport(id: SportId): void {
  try {
    localStorage.setItem(LAST_KEY, id)
  } catch {
    /* storage unavailable */
  }
}
export function lastSport(): AvailableSport {
  let id: string | null = null
  try {
    id = localStorage.getItem(LAST_KEY)
  } catch {
    /* storage unavailable */
  }
  return AVAILABLE.find((s) => s.id === id) ?? AVAILABLE[0]
}

export const SPORTS: Sport[] = [
  { id: 'badminton', status: 'available', route: '/badminton', formats: '1v1 · 2v2', object: 'shuttle' },
  { id: 'football', status: 'available', route: '/football', formats: '5v5', object: 'ball' },
  // a part of football with its own app: one goalkeeper, filmed from behind their goal
  { id: 'goalkeeper', status: 'available', route: '/goalkeeper', formats: '1 cam', object: 'ball' },
  { id: 'tennis', status: 'planned', formats: '1v1 · 2v2', object: 'ball' },
  { id: 'padel', status: 'planned', formats: '2v2', object: 'ball' },
  { id: 'squash', status: 'planned', formats: '1v1', object: 'ball' },
  { id: 'table_tennis', status: 'planned', formats: '1v1 · 2v2', object: 'ball' },
  { id: 'volleyball', status: 'planned', formats: '6v6 · 2v2', object: 'ball' },
]

/** the sports that can be analysed today, each with the address of its app */
export const AVAILABLE = SPORTS.filter((s): s is AvailableSport => s.status === 'available' && !!s.route)
