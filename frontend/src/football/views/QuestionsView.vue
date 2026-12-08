<script setup lang="ts">
// One question at a time, the most useful first. Each answer is saved at once (names.yaml); the results are
// recomputed only when the owner stops, whenever they want.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import DoubtClip, { type Doubt } from '../components/DoubtClip.vue'
import SlowLoading from '../components/SlowLoading.vue'
import { api, followJob, isRunning, type Job } from '../lib/api'
import { clock } from '../lib/format'

interface Question extends Doubt {
  id: string
  /** the player the piece was given to */
  player: string
  name: string
  camera: string
  picture: string
  /** why the analysis asks, as a sentence */
  why: string
}
interface Named {
  id: string
  name: string | null
  pictures?: string[]
}
type Choice = 'yes' | 'no' | 'skip' | string

const props = defineProps<{ match: string }>()
const { t } = useI18n()
const router = useRouter()
/** this round's questions */
const list = ref<Question[] | null>(null)
const players = ref<Named[]>([])
const index = ref(0)
/** answers given on this page: the last one can be taken back */
const given = ref<{ question: Question; choice: Choice }[]>([])
/** answers saved that the results do not have yet */
const pending = ref(false)
const busy = ref(false)
const job = ref<Job | null>(null)
const error = ref('')
let stop: (() => void) | null = null

async function load() {
  const [found, people] = await Promise.all([api.questions(props.match), api.players(props.match)])
  list.value = found.questions as Question[]
  pending.value = found.pending
  players.value = people as Named[]
  index.value = 0
  given.value = []
}
onMounted(() =>
  load().catch((e) => {
    error.value = (e as Error).message
  }),
)
onUnmounted(() => stop?.())

const named = computed(() => players.value.filter((p) => p.name))
const byId = computed(() => Object.fromEntries(players.value.map((p) => [p.id, p])))
const current = computed(() => list.value?.[index.value])
const running = computed(() => isRunning(job.value))
const answered = computed(() => given.value.filter((g) => g.choice !== 'skip').length)
const last = computed(() => given.value[given.value.length - 1])
const stepsDone = computed(() => (job.value ? job.value.steps.filter((s) => s.state === 'done').length : 0))
const results = computed(() => ({ name: 'football-match', params: { id: props.match, tab: 'results' } }))

async function choose(choice: Choice) {
  const question = current.value
  if (!question || !choice || busy.value) return
  busy.value = true
  error.value = ''
  try {
    if (choice === 'skip') await api.skip(props.match, question.id)
    else {
      await api.answer(props.match, question, choice)
      pending.value = true
    }
    given.value.push({ question, choice })
    index.value++
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
function chooseOther(event: Event) {
  const select = event.target as HTMLSelectElement
  choose(select.value)
  select.value = ''
}

async function undo() {
  const g = last.value
  if (!g || busy.value) return
  busy.value = true
  try {
    if (g.choice === 'skip') await api.skip(props.match, g.question.id, true)
    else pending.value = (await api.undo(props.match, g.question, g.choice)).pending
    given.value.pop()
    index.value--
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}

// stop here: the results, recomputed first if answers are waiting
async function finish() {
  if (!pending.value) {
    router.push(results.value)
    return
  }
  error.value = ''
  try {
    job.value = await api.recompute(props.match)
    stop = followJob(job.value.id, (state) => {
      job.value = state
      if (state.state === 'done') router.push(results.value)
    })
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function cancel() {
  if (!job.value) return
  try {
    job.value = await api.cancel(job.value.id)
  } catch (e) {
    error.value = (e as Error).message
  }
}
const said = (g: { choice: Choice }) =>
  ['yes', 'no', 'skip'].includes(g.choice)
    ? t(`football.questions.said.${g.choice}`)
    : t('football.questions.said.other', { name: g.choice })
</script>

<template>
  <div class="fb">
    <div class="spread">
      <div class="stack">
        <h2>{{ t('football.questions.title') }}</h2>
        <small>{{ t('football.questions.help') }}</small>
      </div>
      <button v-if="list && named.length" class="btn primary main" :disabled="running" @click="finish">
        {{
          running
            ? t('football.players.recomputingShort')
            : current
              ? t('football.questions.stopHere')
              : t('football.next.results')
        }}
      </button>
    </div>
    <p v-if="error" class="error-box">{{ error }}</p>

    <div v-if="job" class="notice stack">
      <template v-if="running">
        <div class="spread">
          <span>{{ t('football.questions.recomputing') }} ({{ stepsDone }}/{{ job.steps.length }})</span>
          <button class="btn danger sm" @click="cancel">■ {{ t('football.analysis.stop') }}</button>
        </div>
        <div class="progress thin"><div :style="{ width: (100 * stepsDone) / job.steps.length + '%' }"></div></div>
      </template>
      <template v-else-if="job.state === 'cancelled'">{{ t('football.questions.cancelled') }}</template>
      <template v-else-if="job.state === 'failed'">{{ t('football.failed', { msg: job.error }) }}</template>
    </div>
    <p v-else-if="pending && list" class="muted">{{ t('football.questions.pending') }}</p>

    <p v-if="list && !named.length" class="notice">
      {{ t('football.questions.nameFirst') }}
      <RouterLink :to="{ name: 'football-match', params: { id: match, tab: 'players' } }">{{
        t('football.tabs.players')
      }}</RouterLink>
    </p>
    <SlowLoading v-else-if="!list" :label="t('football.questions.looking')" />
    <p v-else-if="!list.length" class="notice">{{ t('football.questions.none') }}</p>

    <template v-else-if="current">
      <div class="stack">
        <div class="spread">
          <b>{{ t('football.questions.count', { n: index + 1, total: list.length }) }}</b>
          <small>{{ t('football.questions.answers', answered) }}</small>
        </div>
        <div class="progress thin"><div :style="{ width: (100 * index) / list.length + '%' }"></div></div>
      </div>
      <article :key="current.id" class="panel hud question">
        <header>
          <h3>{{ t('football.questions.isIt', { name: current.name }) }}</h3>
          <small>{{ current.camera }} · {{ clock(current.time) }}</small>
        </header>
        <DoubtClip v-if="current.video_url" :key="current.id" :question="current" />
        <div class="compare">
          <figure>
            <img :src="current.picture" alt="" />
            <figcaption>{{ t('football.questions.thisPlayer') }}</figcaption>
          </figure>
          <figure v-for="src in (byId[current.player]?.pictures || []).slice(0, 2)" :key="src">
            <img :src="src" alt="" loading="lazy" />
            <figcaption>{{ current.name }}</figcaption>
          </figure>
        </div>
        <small>{{ t('football.questions.why', { why: current.why }) }}</small>
        <div class="answers">
          <button class="btn big" :disabled="busy" @click="choose('yes')">{{ t('football.yes') }}</button>
          <button class="btn big" :disabled="busy" @click="choose('no')">{{ t('football.no') }}</button>
          <select class="other" :disabled="busy" :aria-label="t('football.questions.another')" @change="chooseOther">
            <option value="">{{ t('football.questions.itIs') }}</option>
            <option v-for="p in named.filter((q) => q.name !== current?.name)" :key="p.id" :value="p.name ?? ''">
              {{ p.name }}
            </option>
          </select>
          <button class="btn ghost skip" :disabled="busy" @click="choose('skip')">
            {{ t('football.questions.skip') }}
          </button>
        </div>
      </article>
    </template>

    <section v-else class="panel">
      <h3>{{ t('football.questions.over') }}</h3>
      <p>{{ t('football.questions.given', answered) }} {{ t('football.questions.more') }}</p>
      <div class="row">
        <button class="btn primary" :disabled="running" @click="finish">{{ t('football.next.results') }}</button>
      </div>
    </section>

    <div v-if="last && !running" class="row undo">
      <small>{{ t('football.questions.last', { name: last.question.name, said: said(last) }) }}</small>
      <button class="btn ghost sm" :disabled="busy" @click="undo">↶ {{ t('football.calibrate.undo') }}</button>
    </div>
  </div>
</template>

<style scoped>
.main {
  min-width: 260px;
}
.question {
  max-width: 720px;
}
.compare {
  display: flex;
  gap: 8px;
  overflow-x: auto;
}
/* the pictures to compare (not the video above them: its own component) */
.compare figure {
  margin: 0;
  display: grid;
  gap: 4px;
  justify-items: center;
  flex: none;
}
.compare figure img {
  height: 150px;
  border-radius: var(--radius);
  background: var(--panel-2);
}
.compare figure:first-child img {
  outline: 2px solid var(--accent);
}
.compare figcaption {
  font-size: 12px;
  color: var(--muted);
}
.answers {
  display: grid;
  gap: 8px;
  grid-template-columns: 1fr 1fr;
}
.answers .big {
  min-height: 48px;
  font-size: 16px;
}
.answers .other,
.answers .skip {
  grid-column: 1 / -1;
}
.undo {
  justify-content: space-between;
  max-width: 720px;
}
</style>
