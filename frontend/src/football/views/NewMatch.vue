<script setup lang="ts">
// A new match, step by step: the videos (checked one by one, with where to put the cameras), the teams, the
// players (optional), the match (name, date, how many play and whether there is a referee, pitch, score if
// known), then a last look before creating it.
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import CameraTips from '../components/CameraTips.vue'
import { api, type Formats, type GoalkeeperHabit, type VideoAdvice, type VideoFile } from '../lib/api'
import { COLOURS, GOALKEEPERS, colourKey, swatch } from '../lib/colours'
import { duration, num } from '../lib/format'
import '../football.css'

type Check = VideoAdvice | { loading: true } | { error: string }

const { t, locale } = useI18n()
const router = useRouter()
const STEPS = ['videos', 'teams', 'players', 'match', 'check']
const step = ref(0)
const videos = ref<VideoFile[]>([])
/** paths, in camera order */
const chosen = ref<string[]>([])
/** path -> what the server says of the video */
const checks = reactive<Record<string, Check>>({})
const uploads = ref<{ name: string; progress: number; error: string }[]>([])
const busy = ref(false)
const error = ref('')
const today = new Date()
const form = reactive({
  name: '',
  date: today.toISOString().slice(0, 10),
  teams: [
    {
      name: t('football.new.teamA'),
      colour: 'white',
      goalkeeper: 'rotating' as GoalkeeperHabit,
      goalkeeper_colour: '',
    },
    { name: t('football.new.teamB'), colour: '', goalkeeper: 'rotating' as GoalkeeperHabit, goalkeeper_colour: '' },
  ],
  roster: [[], []] as string[][],
  typing: ['', ''],
  pitch: { length_m: '' as number | '', width_m: '' as number | '' },
  score: { A: '' as number | '', B: '' as number | '' },
  // the game: players of a team on the pitch (goalkeeper included), a referee or not and their colour
  game: { players: 5 as number | '', referee: false, referee_colour: '' },
})
// the games the analysis knows (5 to 11 a side) and the pitch of each: asked to the server, which decides
const formats = ref<Formats>({ min: 5, max: 11, default: 5, pitches: {} })
const perSide = computed(() => Number(form.game.players) || formats.value.default)
const gameOk = computed(
  () => Number.isInteger(perSide.value) && perSide.value >= formats.value.min && perSide.value <= formats.value.max,
)
const pitch = computed(() => formats.value.pitches[String(perSide.value)])
const defaultName = computed(() =>
  t(perSide.value === 5 ? 'football.new.defaultName' : 'football.new.defaultNameOf', {
    n: perSide.value,
    date: new Date(form.date || today).toLocaleDateString(locale.value === 'fr' ? 'fr-FR' : 'en-GB', {
      weekday: 'long',
      day: 'numeric',
      month: 'long',
    }),
  }),
)

const load = async () => {
  videos.value = await api.videos()
  formats.value = await api.formats()
}
onMounted(() =>
  load().catch((e) => {
    error.value = (e as Error).message
  }),
)

// each chosen video is checked once (size, frame rate, sound...)
watch(
  chosen,
  (list) => {
    for (const path of list) {
      if (checks[path]) continue
      checks[path] = { loading: true }
      api
        .checkVideo(path)
        .then((c) => {
          checks[path] = c
        })
        .catch((e) => {
          checks[path] = { error: (e as Error).message }
        })
    }
  },
  { deep: true },
)
const advice = (path: string): VideoAdvice | null => {
  const c = checks[path]
  return c && 'verdict' in c ? c : null
}
const checking = (path: string) => !!checks[path] && 'loading' in checks[path]
const checkError = (path: string) => {
  const c = checks[path]
  return c && 'error' in c ? c.error : ''
}

async function send(event: Event) {
  const input = event.target as HTMLInputElement
  const room = await api.disk().catch(() => null)
  for (const file of Array.from(input.files || [])) {
    const item = reactive({ name: file.name, progress: 0, error: '' })
    uploads.value.push(item)
    // a copy that cannot fit is not even started (it would fill the disk and stop halfway)
    if (room && file.size > room.free_bytes) {
      item.error = t('football.new.tooBig', { size: num(file.size / 1e9), free: num(room.free_bytes / 1e9) })
      continue
    }
    try {
      const done = await api.upload(file, (p) => {
        item.progress = p
      })
      item.progress = 1
      await load()
      if (!chosen.value.includes(done.path)) chosen.value.push(done.path)
    } catch (e) {
      item.error = (e as Error).message
    }
  }
  input.value = ''
}
const toggle = (path: string) => {
  chosen.value = chosen.value.includes(path) ? chosen.value.filter((p) => p !== path) : [...chosen.value, path]
}
function move(k: number, by: number) {
  const list = [...chosen.value]
  ;[list[k], list[k + by]] = [list[k + by], list[k]]
  chosen.value = list
}
const nameOf = (path: string) => videos.value.find((v) => v.path === path)?.name || path.split('/').pop() || path
function addPlayer(k: number) {
  for (const name of form.typing[k]
    .split(/[,\n]/)
    .map((n) => n.trim())
    .filter(Boolean)) {
    if (!form.roster.flat().includes(name)) form.roster[k].push(name)
  }
  form.typing[k] = ''
}

const blocking = computed(() => chosen.value.filter((p) => advice(p)?.verdict === 'error'))
const longest = computed(() => Math.max(0, ...chosen.value.map((p) => advice(p)?.duration_s || 0)))
const detectTime = computed(() => chosen.value.reduce((s, p) => s + (advice(p)?.detect_minutes || 0), 0))
const valid = computed(() => [
  chosen.value.length > 0,
  form.teams.every((x) => x.name.trim()),
  true,
  gameOk.value,
  true,
])
const can = (k: number) => valid.value.slice(0, k).every(Boolean)
const colourName = (value: string) =>
  value ? t(`football.colour.${colourKey(value)}`) : t('football.composition.mixed')
const verdictClass = (v: string) => (v === 'error' ? 'error' : v === 'warn' ? 'uploaded' : 'done')

async function create() {
  error.value = ''
  busy.value = true
  try {
    const players = form.roster.flatMap((names, k) => names.map((name) => ({ name, team: 'AB'[k] })))
    const { id } = await api.create({
      name: form.name.trim() || defaultName.value,
      date: form.date,
      videos: chosen.value,
      teams: form.teams,
      players,
      pitch: { length_m: form.pitch.length_m || null, width_m: form.pitch.width_m || null },
      game: {
        players_per_side: perSide.value,
        referee: form.game.referee,
        referee_colour: form.game.referee ? form.game.referee_colour : '',
      },
      known: { score: form.score },
    })
    router.push({ name: 'football-match', params: { id, tab: 'analysis' } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="container fb wizard">
    <div class="head">
      <RouterLink :to="{ name: 'football-home' }" class="btn ghost sm">← {{ t('football.back') }}</RouterLink>
      <div class="title-wrap">
        <div class="kicker">{{ t('football.new.kicker') }}</div>
        <h1>{{ t('football.new.title') }}</h1>
      </div>
    </div>

    <ol class="steps-bar" :aria-label="t('football.new.stepsLabel')">
      <li v-for="(s, k) in STEPS" :key="s" :class="{ on: step === k, done: k < step && valid[k] }">
        <button type="button" :disabled="!can(k)" @click="step = k">
          <span class="mark">{{ k < step && valid[k] ? '✓' : k + 1 }}</span>{{ t(`football.new.step.${s}`) }}
        </button>
      </li>
    </ol>

    <!-- 1. the videos -->
    <section v-if="step === 0" class="two-cols">
      <div class="panel hud">
        <header>
          <div class="stack tight">
            <h2>{{ t('football.new.videos.title') }}</h2>
            <small>{{ t('football.new.videos.help') }}</small>
          </div>
          <label class="btn"
            >{{ t('football.new.videos.send') }}<input type="file" accept="video/*" multiple hidden @change="send"
          /></label>
        </header>
        <div v-for="u in uploads" :key="u.name" class="stack tight">
          <small>
            {{ u.name }}
            {{
              u.error
                ? `— ${u.error}`
                : u.progress < 1
                  ? `${Math.round(u.progress * 100)} %`
                  : `— ${t('football.new.videos.sent')}`
            }}
          </small>
          <div v-if="!u.error && u.progress < 1" class="progress thin">
            <div :style="{ width: u.progress * 100 + '%' }"></div>
          </div>
        </div>

        <div v-if="chosen.length" class="stack">
          <b>{{ t('football.new.videos.cameras') }}</b>
          <article v-for="(path, k) in chosen" :key="path" class="camera">
            <div class="spread">
              <div class="row">
                <span class="badge">{{ t('football.camera', { n: k + 1 }) }}</span><b class="name">{{
                  nameOf(path)
                }}</b>
              </div>
              <div class="row">
                <button
                  type="button"
                  class="btn ghost sm"
                  :disabled="k === 0"
                  :aria-label="t('football.new.videos.up')"
                  @click="move(k, -1)"
                >
                  ↑
                </button>
                <button
                  type="button"
                  class="btn ghost sm"
                  :disabled="k === chosen.length - 1"
                  :aria-label="t('football.new.videos.down')"
                  @click="move(k, 1)"
                >
                  ↓
                </button>
                <button type="button" class="btn ghost sm" :aria-label="t('football.remove')" @click="toggle(path)">
                  ✕
                </button>
              </div>
            </div>
            <small v-if="checking(path)" class="muted">{{ t('football.new.videos.checking') }}</small>
            <small v-else-if="checkError(path)" class="muted">{{
              t('football.new.videos.checkFailed', { msg: checkError(path) })
            }}</small>
            <template v-else-if="advice(path)">
              <div class="row facts">
                <span class="badge" :class="verdictClass(advice(path)!.verdict)">{{
                  t(`football.new.videos.quality.${advice(path)!.verdict}`)
                }}</span>
                <small
                  >{{ duration(advice(path)!.duration_s) }} ·
                  {{ t('football.megabytes', { n: num(advice(path)!.size_mb) }) }}</small
                >
              </div>
              <ul class="checks">
                <li v-for="i in advice(path)!.items" :key="i.title" :class="i.level">
                  <b>{{ i.title }}</b> — {{ i.text }}
                </li>
              </ul>
            </template>
          </article>
        </div>

        <div class="stack tight">
          <b>{{ t('football.new.videos.onPc') }}</b>
          <small v-if="!videos.length" class="muted">{{ t('football.new.videos.none') }}</small>
          <label v-for="v in videos" :key="v.path" class="check video">
            <input type="checkbox" :checked="chosen.includes(v.path)" @change="toggle(v.path)" />
            <span
              ><b>{{ v.name }}</b> <small>{{ v.folder }} · {{ t('football.megabytes', { n: v.size_mb }) }}</small></span
            >
          </label>
        </div>
      </div>
      <aside class="panel">
        <h2>{{ t('football.tips.title') }}</h2>
        <CameraTips />
      </aside>
    </section>

    <!-- 2. the teams -->
    <section v-else-if="step === 1" class="cards">
      <fieldset v-for="(x, k) in form.teams" :key="k" class="panel">
        <legend>{{ t('football.composition.team', { id: 'AB'[k] }) }}</legend>
        <label class="field">{{ t('football.name') }}<input v-model="x.name" type="text" /></label>
        <div class="stack tight">
          <small class="label">{{ t('football.composition.colour') }}</small>
          <div class="swatches">
            <button
              v-for="[v, hex] in COLOURS"
              :key="v"
              type="button"
              class="swatch"
              :class="{ on: x.colour === v }"
              :style="{ background: hex }"
              :title="colourName(v)"
              :aria-label="colourName(v)"
              @click="x.colour = v"
            ></button>
            <button type="button" class="btn sm" :class="{ primary: x.colour === '' }" @click="x.colour = ''">
              {{ t('football.composition.mixed') }}
            </button>
          </div>
          <small class="muted">{{
            x.colour === '' ? t('football.composition.mixedHelp') : colourName(x.colour)
          }}</small>
        </div>
        <div class="stack tight">
          <small class="label">{{ t('football.composition.goalkeeper') }}</small>
          <label v-for="g in GOALKEEPERS" :key="g" class="check">
            <input v-model="x.goalkeeper" type="radio" :value="g" />
            <span
              ><b>{{ t(`football.goalkeeper.${g}`) }}</b
              ><template v-if="g !== 'none'"> — {{ t(`football.new.goalkeeperHelp.${g}`) }}</template></span
            >
          </label>
        </div>
        <label v-if="x.goalkeeper !== 'none'" class="field">
          {{ t('football.new.goalkeeperColour') }}
          <select v-model="x.goalkeeper_colour">
            <option value="">{{ t('football.new.goalkeeperSame') }}</option>
            <option v-for="[v] in COLOURS" :key="v" :value="v">{{ colourName(v) }}</option>
          </select>
        </label>
      </fieldset>
    </section>

    <!-- 3. the players -->
    <section v-else-if="step === 2" class="cards">
      <div v-for="(x, k) in form.teams" :key="k" class="panel">
        <h2><span class="dot" :style="{ background: swatch(x.colour) || 'var(--dim)' }"></span> {{ x.name }}</h2>
        <small class="muted">{{ t('football.new.players.help') }}</small>
        <div class="row add">
          <input
            v-model="form.typing[k]"
            type="text"
            :placeholder="t('football.composition.addHelp')"
            @keyup.enter="addPlayer(k)"
          />
          <button type="button" class="btn sm" :disabled="!form.typing[k].trim()" @click="addPlayer(k)">
            {{ t('football.add') }}
          </button>
        </div>
        <div class="row">
          <span v-for="(name, n) in form.roster[k]" :key="name" class="badge person">
            {{ name }}
            <button
              type="button"
              class="x"
              :aria-label="t('football.composition.remove', { name })"
              @click="form.roster[k].splice(n, 1)"
            >
              ✕
            </button>
          </span>
          <small v-if="!form.roster[k].length" class="muted">{{ t('football.new.players.none') }}</small>
        </div>
      </div>
    </section>

    <!-- 4. the match -->
    <section v-else-if="step === 3" class="cards">
      <div class="panel">
        <h2>{{ t('football.new.match.title') }}</h2>
        <label class="field"
          >{{ t('football.name') }}<input v-model="form.name" type="text" :placeholder="defaultName"
        /></label>
        <label class="field">{{ t('football.new.match.date') }}<input v-model="form.date" type="date" /></label>
      </div>
      <div class="panel">
        <h2>{{ t('football.game.title') }}</h2>
        <label class="field">
          {{ t('football.game.players') }}
          <input
            v-model="form.game.players"
            type="number"
            :min="formats.min"
            :max="formats.max"
            step="1"
            inputmode="numeric"
          />
        </label>
        <small class="muted">
          {{ t('football.game.playersHelp', { min: formats.min, max: formats.max }) }}
          <template v-if="gameOk && pitch"> {{ t(`football.game.onPitch.${pitch.kind}`) }}</template>
        </small>
        <p v-if="!gameOk" class="error-box">
          {{ t('football.game.playersWrong', { min: formats.min, max: formats.max }) }}
        </p>
        <div class="stack tight">
          <small class="label">{{ t('football.game.referee') }}</small>
          <label class="check"
            ><input v-model="form.game.referee" type="radio" :value="false" /><span>{{
              t('football.game.refereeNo')
            }}</span></label
          >
          <label class="check"
            ><input v-model="form.game.referee" type="radio" :value="true" /><span>{{
              t('football.game.refereeYes')
            }}</span></label
          >
        </div>
        <template v-if="form.game.referee">
          <label class="field">
            {{ t('football.game.refereeColour') }}
            <select v-model="form.game.referee_colour">
              <option value="">{{ t('football.game.refereeColourUnknown') }}</option>
              <option v-for="[v] in COLOURS" :key="v" :value="v">{{ colourName(v) }}</option>
            </select>
          </label>
          <small class="muted">{{
            form.game.referee_colour ? t('football.game.refereeHelp') : t('football.game.refereeNoColourHelp')
          }}</small>
        </template>
      </div>
      <div class="panel">
        <h2>
          {{ t('football.known.title') }} <small class="muted">{{ t('football.optional') }}</small>
        </h2>
        <small class="muted">{{ t('football.new.match.scoreHelp') }}</small>
        <div class="row">
          <label v-for="(x, k) in form.teams" :key="k" class="field score">
            {{ t('football.known.goalsOf', { team: x.name }) }}
            <input
              v-model="form.score['AB'[k] as 'A' | 'B']"
              type="number"
              min="0"
              inputmode="numeric"
              placeholder="?"
            />
          </label>
        </div>
      </div>
      <div class="panel">
        <h2>
          {{ t('football.new.match.pitch') }} <small class="muted">{{ t('football.optional') }}</small>
        </h2>
        <small class="muted">
          {{ t('football.new.match.pitchHelp') }}
          <template v-if="pitch"> {{ t(`football.new.match.pitchSize.${pitch.kind}`) }}</template>
        </small>
        <div class="row">
          <label class="field score"
            >{{ t('football.new.match.length') }}<input v-model="form.pitch.length_m" type="number" step="0.1" min="10"
          /></label>
          <label class="field score"
            >{{ t('football.new.match.width') }}<input v-model="form.pitch.width_m" type="number" step="0.1" min="5"
          /></label>
        </div>
      </div>
    </section>

    <!-- 5. a last look -->
    <section v-else class="panel hud recap">
      <h2>{{ form.name.trim() || defaultName }}</h2>
      <ul class="sum">
        <li>
          <b>{{ t('football.nCameras', chosen.length) }}</b>: {{ chosen.map(nameOf).join(', ') }}
          <small v-if="longest"> · {{ t('football.new.check.video', { length: duration(longest) }) }}</small>
        </li>
        <li v-for="(x, k) in form.teams" :key="k">
          <span class="dot" :style="{ background: swatch(x.colour) || 'var(--dim)' }"></span>
          <b> {{ x.name }}</b>: {{ colourName(x.colour).toLowerCase() }},
          {{ t('football.new.check.goalkeeper', { habit: t(`football.goalkeeper.${x.goalkeeper}`).toLowerCase() })
          }}<template v-if="form.roster[k].length">, {{ t('football.nPlayers', form.roster[k].length) }}</template>
        </li>
        <li>
          <b>{{ t('football.game.aSide', { n: perSide }) }}</b>:
          {{ form.game.referee ? t('football.game.withReferee') : t('football.game.noReferee')
          }}<template v-if="form.game.referee && form.game.referee_colour">
            ({{ colourName(form.game.referee_colour).toLowerCase() }})</template
          >
        </li>
        <li v-if="form.score.A !== '' || form.score.B !== ''">
          {{ t('football.new.check.score', { a: form.score.A || 0, b: form.score.B || 0 }) }}
        </li>
      </ul>
      <p v-if="blocking.length" class="error-box">
        {{ t('football.new.check.weak', { videos: blocking.map(nameOf).join(', ') }) }}
      </p>
      <div class="next">
        <b>{{ t('football.new.check.then') }}</b>
        <ol>
          <li>{{ t('football.new.check.calibrate') }}</li>
          <li>
            {{ t('football.new.check.analyse')
            }}<template v-if="detectTime">
              {{ t('football.new.check.about', { time: duration(detectTime * 60 * 1.15) }) }}</template
            >.
            {{ t('football.new.check.close') }}
          </li>
          <li>{{ t('football.new.check.name') }}</li>
        </ol>
      </div>
      <p v-if="error" class="error-box">{{ error }}</p>
    </section>

    <div class="row nav">
      <!-- the same place for both buttons at every step: nothing moves under the cursor -->
      <button type="button" class="btn" :disabled="step === 0" @click="step--">← {{ t('football.previous') }}</button>
      <span class="grow"></span>
      <small v-if="step === 0 && !chosen.length" class="muted">{{ t('football.new.videos.pick') }}</small>
      <button
        v-if="step < STEPS.length - 1"
        type="button"
        class="btn primary go"
        :disabled="!valid[step]"
        @click="step++"
      >
        {{ t('football.forward') }} →
      </button>
      <button v-else type="button" class="btn primary go" :disabled="busy || !chosen.length || !gameOk" @click="create">
        {{ busy ? t('football.new.creating') : t('football.new.create') }}
      </button>
    </div>
  </main>
</template>

<style scoped>
.head {
  display: flex;
  align-items: center;
  gap: 14px;
}
.title-wrap {
  min-width: 0;
  flex: 1;
}
.tight {
  gap: 3px;
}
.steps-bar {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 6px;
}
.steps-bar button {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 8px;
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 8px 10px;
  color: var(--muted);
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  cursor: pointer;
  white-space: nowrap;
}
.steps-bar button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.steps-bar .mark {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  flex: none;
  font-size: 12px;
  background: var(--panel-2);
  border: 1px solid var(--line);
}
.steps-bar li.on button {
  border-color: var(--accent);
  color: var(--text);
}
.steps-bar li.on .mark {
  border-color: var(--accent);
  color: var(--accent);
}
.steps-bar li.done .mark {
  background: var(--accent-2);
  color: #04121c;
  border-color: transparent;
}
.two-cols {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr);
  align-items: start;
}
.camera {
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 10px 12px;
  display: grid;
  gap: 6px;
}
.camera .name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 260px;
}
.checks {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 3px;
  font-size: 13px;
  color: var(--muted);
}
.checks li.warn::marker {
  color: var(--orange);
}
.checks li.error {
  color: var(--danger);
}
.video {
  border-bottom: 1px solid var(--line);
  padding: 8px 4px;
}
.label {
  font-weight: 600;
}
.swatches {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.swatch {
  width: 32px;
  height: 32px;
  padding: 0;
  border-radius: 50%;
  border: 2px solid var(--line);
  cursor: pointer;
}
.swatch.on {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.add input {
  flex: 1;
}
.person {
  text-transform: none;
  letter-spacing: 0;
  font-size: 13px;
  padding-right: 4px;
}
.person .x {
  border: 0;
  background: transparent;
  color: var(--muted);
  font-size: 11px;
  padding: 0 4px;
  cursor: pointer;
}
.score {
  max-width: 160px;
}
.recap {
  gap: 14px;
}
.sum {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 6px;
}
.next {
  display: grid;
  gap: 6px;
  padding: 12px;
  border-radius: var(--radius);
  background: var(--panel-2);
}
.next ol {
  margin: 0;
  padding-left: 20px;
  display: grid;
  gap: 4px;
  color: var(--muted);
  font-size: 14px;
}
.nav {
  position: sticky;
  bottom: 0;
  padding: 10px 0;
  background: var(--bg);
  border-top: 1px solid var(--line);
}
.grow {
  flex: 1;
}
/* the same width whether it says "next" or "create the match" */
.go {
  min-width: 170px;
}
@media (max-width: 860px) {
  .two-cols {
    grid-template-columns: 1fr;
  }
}
@media (max-width: 760px) {
  .steps-bar {
    display: flex;
    overflow-x: auto;
  }
  .steps-bar li {
    flex: none;
  }
}
</style>
