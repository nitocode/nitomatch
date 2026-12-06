<script setup lang="ts">
/**
 * Demo: the setup wizard of the badminton app on a fake video generated in the browser
 * (lib/sim), with the demo HUD. No backend involved, so it also works on the website.
 */
import { computed, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import HudDesigner from '../components/HudDesigner.vue'
import JobResults from '../components/JobResults.vue'
import SimPlayer from '../components/SimPlayer.vue'
import type { HudSettings, Mode } from '../lib/api'
import { defaultHud, playerColors } from '../lib/hud'
import type { ReplayScene } from '../lib/replay'
import { buildMatch, type V2 } from '../lib/sim/match'
import type { CameraKey } from '../lib/sim/render'
import { simReplay } from '../lib/sim/replay'
import { simStats } from '../lib/sim/stats'

const { t, locale } = useI18n()

type Step = 'video' | 'court' | 'players' | 'hud' | 'run'
const STEPS: Step[] = ['video', 'court', 'players', 'hud', 'run']
const step = ref<Step>('video')
const stepIndex = computed(() => STEPS.indexOf(step.value))

// ---- the fake video
const camera = ref<CameraKey>('broadcast')
const mode = ref<Mode>('doubles')
const level = ref<'club' | 'pro'>('club')
const seed = ref(7)
const playing = ref(true)

// ---- court: corners clicked "by hand", then snapped
const CLICK_ERR: V2[] = [
  [-9, 7],
  [11, -6],
  [-7, -9],
  [8, 10],
]
const snapK = ref(1)
let anim = 0
function snap() {
  cancelAnimationFrame(anim)
  const t0 = performance.now()
  const from = snapK.value
  const go = (now: number) => {
    const u = Math.min(1, (now - t0) / 500)
    snapK.value = from * (1 - u * u * (3 - 2 * u))
    if (u < 1) anim = requestAnimationFrame(go)
  }
  anim = requestAnimationFrame(go)
}
const cornerOffset = computed<V2[]>(() => CLICK_ERR.map(([x, y]) => [x * snapK.value, y * snapK.value]))
const snapped = computed(() => snapK.value < 0.02)

// ---- players
const teams = ref<[string, string]>(['Volants', 'Smash Club'])
const names = ref<string[]>(['Léa', 'Malik', 'Inès', 'Tom'])
const slots = computed(() => (mode.value === 'doubles' ? [0, 1, 2, 3] : [0, 2]))
const slotNames = computed(() => (mode.value === 'doubles' ? names.value : [names.value[0], names.value[2]]))

// ---- HUD
const hud = reactive<HudSettings>(defaultHud((locale.value as 'fr' | 'en') ?? 'fr'))
watch(locale, (l) => (hud.lang = l as 'fr' | 'en'))

// ---- analysis (simulated)
const STAGES = ['video', 'pose', 'shuttle', 'events', 'score', 'coach', 'render'] as const
const withShuttle = ref(true)
const progress = ref(-1)
let timer = 0
const running = computed(() => progress.value >= 0 && progress.value < STAGES.length)
const finished = computed(() => progress.value >= STAGES.length)
function run() {
  clearInterval(timer)
  progress.value = 0
  timer = window.setInterval(() => {
    progress.value += 1
    if (!withShuttle.value && STAGES[progress.value] === 'shuttle') progress.value += 1
    if (progress.value >= STAGES.length) clearInterval(timer)
  }, 650)
}
onBeforeUnmount(() => {
  clearInterval(timer)
  cancelAnimationFrame(anim)
})

const overlay = computed(() => {
  if (step.value === 'court') return 'court'
  if (step.value === 'players') return 'players'
  if (step.value === 'video' || (step.value === 'run' && !finished.value)) return 'none'
  return 'hud'
})

// ---- results: the real result tabs, fed with the simulated match (same seed as the video)
const match = computed(() => buildMatch({ mode: mode.value, seed: seed.value, level: level.value, rallies: 8 }))
const phase = ref<'setup' | 'results'>('setup')
const resultsTab = ref<'video' | 'rallies' | 'stats' | 'coach' | 'replay'>('video')
const resultPlayer = ref<InstanceType<typeof SimPlayer>>()
const colors = computed(() => playerColors(hud, mode.value))
const stats = computed(() =>
  phase.value === 'results' ? simStats(match.value, slotNames.value, teams.value, colors.value) : null,
)
const loadReplay = (t0: number, t1: number) =>
  new Promise<ReplayScene>((ok) =>
    setTimeout(() => ok(simReplay(match.value, t0, t1, slotNames.value, teams.value, colors.value, camera.value)), 400),
  )
function showResults() {
  phase.value = 'results'
  resultsTab.value = 'video'
  window.scrollTo({ top: 0, behavior: 'smooth' })
}
function seekVideo(time: number) {
  const p = resultPlayer.value
  if (!p) return
  p.time = Math.max(0.6, time - 0.5)
  resultPlaying.value = true
}
const resultPlaying = ref(true)
watch(finished, (f) => {
  if (f) setTimeout(showResults, 500)
})

function go(s: Step) {
  step.value = s
  playing.value = true
}
const next = () => go(STEPS[Math.min(STEPS.length - 1, stepIndex.value + 1)])
const prev = () => go(STEPS[Math.max(0, stepIndex.value - 1)])
</script>

<template>
  <main class="container demo">
    <header class="head">
      <span class="kicker">{{ t('demo.kicker') }}</span>
      <h1>{{ t('demo.title') }}</h1>
      <p class="muted">{{ t('demo.lead') }}</p>
    </header>

    <template v-if="phase === 'setup'">
      <ol class="stepper">
        <li v-for="(s, k) in STEPS" :key="s">
          <button
            :class="{ on: step === s, done: k < stepIndex }"
            :aria-current="step === s ? 'step' : undefined"
            @click="go(s)"
          >
            <span class="num">{{ k < stepIndex ? '✓' : k + 1 }}</span>
            <span class="lbl">{{ t(`demo.steps.${s}`) }}</span>
          </button>
        </li>
      </ol>

      <div class="layout" :class="{ wide: step === 'hud' }">
        <section class="stage">
          <div class="panel hud stage-panel">
            <SimPlayer
              v-model:playing="playing"
              :mode="mode"
              :seed="seed"
              :level="level"
              :camera="camera"
              :hud="hud"
              :names="slotNames"
              :teams="teams"
              :overlay="overlay"
              :corner-offset="cornerOffset"
              :logo="hud.logo"
              controls
            />
            <div v-if="step === 'run' && running" class="busy">
              <div class="kicker">{{ t(`demo.run.stages.${STAGES[progress]}`) }}</div>
              <div class="progress"><div :style="{ width: `${(progress / STAGES.length) * 100}%` }" /></div>
            </div>
          </div>
        </section>

        <aside class="side">
          <!-- 1. video -->
          <div v-if="step === 'video'" class="panel step">
            <h3>{{ t('demo.video.title') }}</h3>
            <p class="small muted">{{ t('demo.video.help') }}</p>
            <div class="field">
              <span class="label">{{ t('demo.video.camera') }}</span>
              <div class="cams">
                <button
                  v-for="c in ['broadcast', 'corner', 'side'] as const"
                  :key="c"
                  :class="['cam', { on: camera === c }]"
                  @click="camera = c"
                >
                  <svg viewBox="0 0 60 34" width="60" height="34" aria-hidden="true">
                    <polygon v-if="c === 'broadcast'" points="16,30 44,30 37,6 23,6" />
                    <polygon v-else-if="c === 'corner'" points="6,28 40,31 55,8 26,5" />
                    <polygon v-else points="4,30 56,30 46,8 14,8" />
                    <line v-if="c === 'broadcast'" x1="19" y1="17" x2="41" y2="17" />
                    <line v-else-if="c === 'corner'" x1="17" y1="17" x2="47" y2="19" />
                    <line v-else x1="30" y1="8" x2="30" y2="30" />
                  </svg>
                  <span class="small">{{ t(`demo.video.cameras.${c}`) }}</span>
                </button>
              </div>
            </div>
            <div class="row between">
              <span class="label">{{ t('demo.video.mode') }}</span>
              <div class="seg">
                <button :class="{ on: mode === 'singles' }" @click="mode = 'singles'">{{ t('setup.singles') }}</button>
                <button :class="{ on: mode === 'doubles' }" @click="mode = 'doubles'">{{ t('setup.doubles') }}</button>
              </div>
            </div>
            <div class="row between">
              <span class="label">{{ t('demo.video.level') }}</span>
              <div class="seg">
                <button :class="{ on: level === 'club' }" @click="level = 'club'">{{ t('demo.video.club') }}</button>
                <button :class="{ on: level === 'pro' }" @click="level = 'pro'">{{ t('demo.video.pro') }}</button>
              </div>
            </div>
            <button class="btn" @click="seed = seed * 31 + 11">↻ {{ t('demo.video.another') }}</button>
          </div>

          <!-- 2. court -->
          <div v-if="step === 'court'" class="panel step">
            <h3>{{ t('demo.court.title') }}</h3>
            <p class="small muted">{{ t('demo.court.help') }}</p>
            <div class="row">
              <button class="btn primary" :disabled="snapped" @click="snap">{{ t('demo.court.snap') }}</button>
              <button class="btn ghost" :disabled="!snapped" @click="snapK = 1">{{ t('demo.court.reset') }}</button>
            </div>
            <p v-if="snapped" class="small ok">✓ {{ t('demo.court.snapped') }}</p>
            <p class="small muted">{{ t('demo.court.why') }}</p>
          </div>

          <!-- 3. players -->
          <div v-if="step === 'players'" class="panel step">
            <h3>{{ t('demo.players.title') }}</h3>
            <p class="small muted">{{ t('demo.players.help') }}</p>
            <span class="label">{{ t('demo.players.teams') }}</span>
            <div class="pairs">
              <label class="small muted"
                >{{ t('demo.players.teamA') }}<input v-model="teams[0]" type="text" maxlength="16"
              /></label>
              <label class="small muted"
                >{{ t('demo.players.teamB') }}<input v-model="teams[1]" type="text" maxlength="16"
              /></label>
            </div>
            <span class="label">{{ t('demo.players.names') }}</span>
            <div class="pairs">
              <input
                v-for="k in slots"
                :key="k"
                v-model="names[k]"
                type="text"
                maxlength="14"
                :aria-label="`${t('demo.players.names')} ${k + 1}`"
              />
            </div>
          </div>

          <!-- 4. HUD -->
          <div v-if="step === 'hud'" class="panel step">
            <h3>{{ t('demo.hud.title') }}</h3>
            <p class="small muted">{{ t('demo.hud.help') }}</p>
            <HudDesigner v-model="hud" :mode="mode" :team-names="teams" :player-names="slotNames" demo />
            <p class="small muted">{{ t('demo.hud.note') }}</p>
          </div>

          <!-- 5. analysis -->
          <div v-if="step === 'run'" class="panel step">
            <h3>{{ t('demo.run.title') }}</h3>
            <p class="small muted">{{ t('demo.run.help') }}</p>
            <label class="check"
              ><input v-model="withShuttle" type="checkbox" :disabled="running" />{{ t('demo.run.shuttle') }}</label
            >
            <ol class="stages">
              <li
                v-for="(s, k) in STAGES"
                :key="s"
                :class="{ done: progress > k || finished, now: progress === k, skip: s === 'shuttle' && !withShuttle }"
              >
                {{ t(`demo.run.stages.${s}`) }}
              </li>
            </ol>
            <button class="btn primary" :disabled="running" @click="run">
              {{ finished ? t('demo.run.again') : t('demo.run.start') }}
            </button>
            <template v-if="finished">
              <h4 class="ok">✓ {{ t('demo.run.done') }}</h4>
              <button class="btn primary" @click="showResults">{{ t('demo.seeResults') }} →</button>
            </template>
          </div>

          <div class="nav">
            <button v-if="stepIndex > 0" class="btn" @click="prev">← {{ t('demo.prev') }}</button>
            <span />
            <button v-if="step !== 'run'" class="btn primary" @click="next">{{ t('demo.next') }} →</button>
          </div>
        </aside>
      </div>
    </template>

    <template v-else-if="stats">
      <div class="res-head">
        <button class="btn ghost sm" @click="phase = 'setup'">← {{ t('demo.backToSetup') }}</button>
        <div>
          <div class="kicker">{{ t('status.done') }} · {{ t('demo.simulatedTag') }}</div>
          <h2>{{ t('demo.resultsTitle') }}</h2>
        </div>
      </div>
      <JobResults v-model:tab="resultsTab" :stats="stats" :load-replay="loadReplay" @seek="seekVideo">
        <template #video>
          <SimPlayer
            ref="resultPlayer"
            v-model:playing="resultPlaying"
            :mode="mode"
            :seed="seed"
            :level="level"
            :camera="camera"
            :hud="hud"
            :names="slotNames"
            :teams="teams"
            :logo="hud.logo"
            overlay="hud"
            controls
          />
          <p class="small muted">{{ t('demo.videoNote') }}</p>
        </template>
      </JobResults>
      <div class="panel cta">
        <p class="small">{{ t('demo.run.installHelp') }}</p>
        <RouterLink to="/docs" class="btn primary sm">{{ t('demo.run.install') }} →</RouterLink>
      </div>
    </template>
  </main>
</template>

<style scoped>
.head {
  max-width: 760px;
  margin: 8px 0 20px;
}
.head h1 {
  font-size: clamp(28px, 4vw, 40px);
  margin: 6px 0 8px;
}
.head p {
  margin: 0;
}
.stepper {
  list-style: none;
  margin: 0 0 16px;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
}
.stepper button {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--muted);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
}
.stepper .num {
  display: grid;
  place-items: center;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  border: 1px solid var(--line);
  font-size: 13px;
  flex: none;
}
.stepper button.on {
  border-color: var(--accent);
  color: var(--text);
}
.stepper button.on .num {
  background: var(--accent);
  border-color: var(--accent);
  color: #04121c;
}
.stepper button.done .num {
  color: var(--accent-2);
  border-color: rgba(92, 242, 166, 0.5);
}
.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 380px;
  gap: 16px;
  align-items: start;
}
.layout.wide {
  grid-template-columns: minmax(0, 1fr) 420px;
}
.stage {
  position: sticky;
  top: 72px;
}
.stage-panel {
  padding: 10px;
}
.busy {
  margin-top: 10px;
  display: grid;
  gap: 8px;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}
.step {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.step h3 {
  font-size: 18px;
}
.step p {
  margin: 0;
}
.label {
  font-weight: 600;
  font-size: 14px;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.row.between {
  justify-content: space-between;
}
.cams {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}
.cam {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 10px 6px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: transparent;
  color: var(--muted);
  font: inherit;
  cursor: pointer;
  text-align: center;
}
.cam svg {
  fill: rgba(92, 242, 166, 0.25);
  stroke: var(--accent-2);
  stroke-width: 1.5;
}
.cam.on {
  border-color: var(--accent);
  color: var(--text);
  background: rgba(79, 216, 255, 0.07);
}
.pairs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.pairs label {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.ok {
  color: var(--accent-2);
}
h4 {
  margin: 4px 0 0;
}
.stages {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}
.stages li {
  position: relative;
  padding-left: 22px;
  font-size: 14px;
  color: var(--dim);
}
.stages li::before {
  content: '';
  position: absolute;
  left: 2px;
  top: 5px;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  border: 2px solid var(--line);
}
.stages li.now {
  color: var(--text);
}
.stages li.now::before {
  border-color: var(--accent);
  border-top-color: transparent;
  animation: spin 0.8s linear infinite;
}
.stages li.done {
  color: var(--muted);
}
.stages li.done::before {
  background: var(--accent-2);
  border-color: var(--accent-2);
}
.stages li.skip {
  text-decoration: line-through;
  opacity: 0.5;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
.cta {
  display: flex;
  flex-direction: column;
  gap: 10px;
  align-items: flex-start;
  border-color: rgba(92, 242, 166, 0.4);
}
.res-head {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 16px;
}
.res-head h2 {
  font-size: 22px;
}
.cta {
  margin-top: 16px;
}
.nav {
  display: flex;
  justify-content: space-between;
  gap: 10px;
}
@media (max-width: 1100px) {
  .layout,
  .layout.wide {
    grid-template-columns: 1fr;
  }
  .stage {
    position: static;
  }
}
@media (max-width: 640px) {
  .stepper {
    gap: 4px;
  }
  .stepper .lbl {
    display: none;
  }
  .stepper button {
    justify-content: center;
  }
  .pairs,
  .cams {
    grid-template-columns: 1fr;
  }
  .cams {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
</style>
