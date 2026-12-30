import { createRouter, createWebHistory, type RouteRecordRaw } from 'vue-router'
import LandingView from './views/LandingView.vue'
import { SITE } from './lib/site'
import { rememberSport, type SportId } from './lib/sports'

// on the public website there is no backend: the app pages explain how to install it
const localOnly = () => import('./views/LocalOnlyView.vue')

// The build of the website reads the one-word addresses below (vite.config.ts, sitePages)
// to write a file per page, so that a direct link to /docs answers 200 on GitHub Pages.
// Keep each of them on the line of its "path" or "alias" key, as a quoted string.

const pages: RouteRecordRaw[] = [
  { path: '/', name: 'landing', component: LandingView },
  { path: '/demo', name: 'demo', component: () => import('./views/DemoView.vue') },
  { path: '/legal', alias: '/mentions-legales', name: 'legal', component: () => import('./views/LegalView.vue') },
  { path: '/docs', name: 'docs', component: () => import('./views/DocsView.vue') },
  {
    path: '/badminton',
    name: 'home',
    component: SITE ? localOnly : () => import('./views/HomeView.vue'),
    meta: { app: true, sport: 'badminton' },
  },
  {
    path: '/badminton/jobs/:id/setup',
    name: 'setup',
    component: SITE ? localOnly : () => import('./views/SetupView.vue'),
    meta: { app: true, sport: 'badminton' },
  },
  {
    path: '/badminton/jobs/:id',
    name: 'job',
    component: SITE ? localOnly : () => import('./views/JobView.vue'),
    meta: { app: true, sport: 'badminton' },
  },
  // football: its matches, a new one step by step, then a match and its tabs (analysis, players,
  // questions, results, export, video; calibrate/<camera> and tag are reached from them)
  {
    path: '/football',
    name: 'football-home',
    component: SITE ? localOnly : () => import('./football/views/FootballHome.vue'),
    meta: { app: true, sport: 'football' },
  },
  {
    path: '/football/new',
    name: 'football-new',
    component: SITE ? localOnly : () => import('./football/views/NewMatch.vue'),
    meta: { app: true, sport: 'football' },
  },
  {
    path: '/football/matches/:id/:tab?/:arg?',
    name: 'football-match',
    component: SITE ? localOnly : () => import('./football/views/FootballMatch.vue'),
    meta: { app: true, sport: 'football' },
  },
  // the goalkeeper (a part of football): the sessions, a new one, then a session and its tabs (analysis, goal,
  // video, results; goal/<view> marks the goal on one view)
  {
    path: '/goalkeeper',
    name: 'goalkeeper-home',
    component: SITE ? localOnly : () => import('./goalkeeper/views/GoalkeeperHome.vue'),
    meta: { app: true, sport: 'goalkeeper' },
  },
  {
    path: '/goalkeeper/new',
    name: 'goalkeeper-new',
    component: SITE ? localOnly : () => import('./goalkeeper/views/NewSession.vue'),
    meta: { app: true, sport: 'goalkeeper' },
  },
  {
    path: '/goalkeeper/sessions/:id/:tab?/:arg?',
    name: 'goalkeeper-session',
    component: SITE ? localOnly : () => import('./goalkeeper/views/GoalkeeperSession.vue'),
    meta: { app: true, sport: 'goalkeeper' },
  },
  // volleyball: the matches, a new one, then a match and its tabs (analysis, court, video, stats, coach,
  // highlights, replay, export; court/<view> marks the court on one view, replay/<rally> opens a rally in 3D).
  // Two versions with the same screens, each a sport of its own: vB (/volleyball) and vA (/volleyball-va, bokc's
  // tracker and ball model); a match page is shared, the match says its version.
  {
    path: '/volleyball',
    name: 'volleyball-home',
    component: SITE ? localOnly : () => import('./volleyball/views/VolleyballHome.vue'),
    meta: { app: true, sport: 'volleyball', engine: 'vb' },
  },
  {
    path: '/volleyball/new',
    name: 'volleyball-new',
    component: SITE ? localOnly : () => import('./volleyball/views/NewMatch.vue'),
    meta: { app: true, sport: 'volleyball', engine: 'vb' },
  },
  {
    path: '/volleyball-va',
    name: 'volleyball-va-home',
    component: SITE ? localOnly : () => import('./volleyball/views/VolleyballHome.vue'),
    meta: { app: true, sport: 'volleyball_va', engine: 'va' },
  },
  {
    path: '/volleyball-va/new',
    name: 'volleyball-va-new',
    component: SITE ? localOnly : () => import('./volleyball/views/NewMatch.vue'),
    meta: { app: true, sport: 'volleyball_va', engine: 'va' },
  },
  {
    path: '/volleyball/match/:id/:tab?/:arg?',
    name: 'volleyball-match',
    component: SITE ? localOnly : () => import('./volleyball/views/VolleyballMatch.vue'),
    meta: { app: true },
  },
  // tennis: its analyses, the preparation of one (the part of the video, the court, the players, the score), then
  // its results in tabs (points, stats, coach, shots, replay, export)
  {
    path: '/tennis',
    name: 'tennis-home',
    component: SITE ? localOnly : () => import('./tennis/views/TennisHome.vue'),
    meta: { app: true, sport: 'tennis' },
  },
  {
    path: '/tennis/jobs/:id/setup',
    name: 'tennis-setup',
    component: SITE ? localOnly : () => import('./tennis/views/TennisSetup.vue'),
    meta: { app: true, sport: 'tennis' },
  },
  {
    path: '/tennis/jobs/:id/:tab?',
    name: 'tennis-job',
    component: SITE ? localOnly : () => import('./tennis/views/TennisJob.vue'),
    meta: { app: true, sport: 'tennis' },
  },
  // table tennis: its analyses, the preparation of one (the part of the video, the table, the players, the score), then
  // its results and their tabs (the match, the statistics, the placement, the advice, the 3D replay, the export)
  {
    path: '/table-tennis',
    name: 'table-tennis-home',
    component: SITE ? localOnly : () => import('./table-tennis/views/TableTennisHome.vue'),
    meta: { app: true, sport: 'table_tennis' },
  },
  {
    path: '/table-tennis/jobs/:id/setup',
    name: 'table-tennis-setup',
    component: SITE ? localOnly : () => import('./table-tennis/views/TableTennisSetup.vue'),
    meta: { app: true, sport: 'table_tennis' },
  },
  {
    path: '/table-tennis/jobs/:id/:tab?',
    name: 'table-tennis-job',
    component: SITE ? localOnly : () => import('./table-tennis/views/TableTennisJob.vue'),
    meta: { app: true, sport: 'table_tennis' },
  },
  // padel: the pages of tennis, on the padel court (tennis/lib/sport.ts)
  {
    path: '/padel',
    name: 'padel-home',
    component: SITE ? localOnly : () => import('./tennis/views/TennisHome.vue'),
    meta: { app: true, sport: 'padel' },
  },
  {
    path: '/padel/jobs/:id/setup',
    name: 'padel-setup',
    component: SITE ? localOnly : () => import('./tennis/views/TennisSetup.vue'),
    meta: { app: true, sport: 'padel' },
  },
  {
    path: '/padel/jobs/:id/:tab?',
    name: 'padel-job',
    component: SITE ? localOnly : () => import('./tennis/views/TennisJob.vue'),
    meta: { app: true, sport: 'padel' },
  },
  // where the videos sent and the analyses are kept on this computer (every sport)
  {
    path: '/storage',
    name: 'storage',
    component: SITE ? localOnly : () => import('./views/StorageView.vue'),
    meta: { app: true },
  },
  // links of the first versions
  { path: '/jobs/:id/setup', redirect: (to) => `/badminton/jobs/${to.params.id}/setup` },
  { path: '/jobs/:id', redirect: (to) => `/badminton/jobs/${to.params.id}` },
]

export const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  scrollBehavior(to, _from, saved) {
    if (saved) return saved
    if (to.hash) return { el: to.hash, top: 72, behavior: 'smooth' }
    return { top: 0 }
  },
  routes: [...pages, { path: '/:pathMatch(.*)*', redirect: '/' }],
})

// "Open the app" goes back to the sport used last
router.afterEach((to) => {
  if (to.meta.sport) rememberSport(to.meta.sport as SportId)
})
