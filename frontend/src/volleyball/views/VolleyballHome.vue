<script setup lang="ts">
// The volleyball home: start a new match, the owner's matches (each with where it stands and its score), a
// bundle brought from another computer, and how to film.
import { computed, onMounted, onUnmounted, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import SportIcon from '../../components/SportIcon.vue'
import '../volleyball.css'
import { api, TEAMS, type MatchCard, type VideoFile } from '../lib/api'
import { engineOf, NEW } from '../lib/engine'
import { longDate, seconds, teamColour, teamName } from '../lib/format'
import SportSwitch from '../../components/SportSwitch.vue'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()
// the list of one version (vB here, vA at /volleyball-va): the other's matches are in its own list
const version = computed(() => engineOf(route))
const all = ref<MatchCard[] | null>(null)
const matches = computed(() => all.value && all.value.filter((m) => (m.engine || 'vb') === version.value))
const gpu = ref<string | null | undefined>(undefined)
const error = ref('')
let timer: number | undefined

async function refresh() {
  try {
    all.value = await api.matches()
    error.value = ''
  } catch (e) {
    error.value = (e as Error).message
  }
  clearTimeout(timer)
  timer = window.setTimeout(refresh, (all.value || []).some((m) => m.job) ? 3000 : 15000)
}

async function remove(match: MatchCard) {
  if (!confirm(t('volleyball.home.confirmDelete', { name: match.name }))) return
  await api.remove(match.id).catch((e) => alert((e as Error).message))
  refresh()
}

onMounted(() => {
  refresh()
  api
    .state()
    .then((s) => (gpu.value = s.gpu))
    .catch(() => {})
})
onUnmounted(() => clearTimeout(timer))

const tabOf = (m: MatchCard) => (m.status === 'analysed' ? 'analysis' : m.status === 'detected' ? 'court' : 'analysis')
const STEPS = ['film', 'create', 'court', 'check', 'learn']
const FILM = ['high', 'where', 'whole', 'fixed', 'light']

// a bundle made on another computer (its Export tab), already on this one
const bringing = reactive({ open: false, bundle: '', video: '', busy: false, error: '' })
const videos = ref<VideoFile[]>([])
async function openImport() {
  bringing.open = !bringing.open
  if (bringing.open && !videos.value.length) videos.value = await api.videos().catch(() => [])
}
async function bring(replace = false) {
  if (!bringing.bundle.trim()) return
  bringing.busy = true
  bringing.error = ''
  try {
    const { id } = await api.importLocal({
      bundle: bringing.bundle.trim(),
      ...(bringing.video ? { video: bringing.video } : {}),
      ...(replace ? { replace: true } : {}),
    })
    router.push({ name: 'volleyball-match', params: { id, tab: 'analysis' } })
  } catch (e) {
    bringing.error = (e as Error).message
  } finally {
    bringing.busy = false
  }
}
</script>

<template>
  <main class="container vb">
    <SportSwitch :current="version === 'va' ? 'volleyball_va' : 'volleyball'" />
    <section class="hero">
      <div class="kicker">{{ t('volleyball.home.kicker') }} · {{ t(`volleyball.engine.${version}.name`) }}</div>
      <h1>{{ t('volleyball.home.title') }}</h1>
      <p class="muted lead">{{ t('volleyball.home.subtitle') }}</p>
      <p class="muted small version">{{ t(`volleyball.engine.${version}.about`) }}</p>
    </section>

    <section class="panel hud start">
      <SportIcon id="volleyball" :size="44" class="icon" />
      <div class="start-title">{{ t('volleyball.home.start') }}</div>
      <div class="muted small">{{ t('volleyball.home.startHelp') }}</div>
      <div class="row actions">
        <RouterLink class="btn primary" :to="{ name: NEW[version] }">{{ t('volleyball.home.new') }}</RouterLink>
        <button class="btn ghost" type="button" :aria-expanded="bringing.open" @click="openImport">
          {{ t('volleyball.home.import') }}
        </button>
      </div>
      <div v-if="gpu !== undefined" class="muted small">
        {{ gpu ? t('volleyball.home.gpu', { gpu }) : t('volleyball.home.noGpu') }}
      </div>
    </section>

    <section v-if="bringing.open" class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('volleyball.home.importTitle') }}</h2>
          <small>{{ t('volleyball.home.importHelp') }}</small>
        </div>
      </header>
      <div class="two">
        <label class="field">
          {{ t('volleyball.home.importBundle') }}
          <input v-model="bringing.bundle" placeholder="exports/nitomatch-volleyball-….zip" />
        </label>
        <label class="field">
          {{ t('volleyball.home.importVideo') }} {{ t('volleyball.optional') }}
          <select v-model="bringing.video">
            <option value="">{{ t('volleyball.home.importFind') }}</option>
            <option v-for="v in videos" :key="v.path" :value="v.path">{{ v.folder }} / {{ v.name }}</option>
          </select>
        </label>
      </div>
      <p v-if="bringing.error" class="error-box">{{ bringing.error }}</p>
      <div class="row">
        <button class="btn primary" :disabled="bringing.busy || !bringing.bundle.trim()" @click="bring(false)">
          {{ bringing.busy ? t('volleyball.home.importing') : t('volleyball.home.importGo') }}
        </button>
        <button v-if="bringing.error" class="btn ghost sm" :disabled="bringing.busy" @click="bring(true)">
          {{ t('volleyball.home.importReplace') }}
        </button>
      </div>
    </section>

    <section class="recent">
      <h2>{{ t('volleyball.home.matches') }}</h2>
      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-else-if="!matches" class="muted">{{ t('volleyball.loading') }}</p>
      <div v-else-if="!matches.length" class="panel empty">
        <b>{{ t('volleyball.home.empty') }}</b>
        <small>{{ t('volleyball.home.emptyHelp') }}</small>
        <ul>
          <li v-for="k in FILM" :key="k">{{ t(`volleyball.film.${k}`) }}</li>
        </ul>
      </div>
      <div v-else class="cards">
        <RouterLink
          v-for="m in matches"
          :key="m.id"
          class="panel match"
          :to="{ name: 'volleyball-match', params: { id: m.id, tab: tabOf(m) } }"
        >
          <header>
            <div class="stack tight">
              <h3>{{ m.name }}</h3>
              <small>{{ longDate(m.date) || t('volleyball.noDate') }}</small>
            </div>
            <span v-if="m.job" class="badge processing">{{ t('volleyball.home.running') }}</span>
            <span v-else-if="m.status === 'analysed'" class="badge done">{{ t('volleyball.home.ready') }}</span>
            <span v-else-if="m.status === 'detected'" class="badge uploaded">{{ t('volleyball.home.toMark') }}</span>
            <span v-else class="badge queued">{{ t('volleyball.home.toAnalyse') }}</span>
          </header>
          <div class="board">
            <div v-for="team in TEAMS" :key="team" class="side">
              <i class="dot" :style="{ background: teamColour(m.teams, team) }"></i>
              <span class="team">{{ teamName(m.teams, team) }}</span>
              <template v-if="m.summary">
                <span v-for="(set, k) in m.summary.sets" :key="k" class="set">{{ set[team] }}</span>
                <b v-if="!m.summary.sets.length" class="set">{{ m.summary.score[team] }}</b>
              </template>
            </div>
          </div>
          <small v-if="m.summary">
            {{ t('volleyball.home.rallies', m.summary.rallies) }}
            <template v-if="m.summary.longest_rally_s != null">
              · {{ t('volleyball.home.longest', { time: seconds(m.summary.longest_rally_s) }) }}
            </template>
          </small>
          <div class="spread">
            <span class="go"
              >{{
                t(
                  m.status === 'analysed'
                    ? 'volleyball.home.goResults'
                    : m.status === 'detected'
                      ? 'volleyball.home.goMark'
                      : 'volleyball.home.goAnalyse',
                )
              }}
              →</span
            >
            <button class="btn sm ghost danger" :disabled="!!m.job" @click.prevent.stop="remove(m)">
              {{ t('volleyball.delete') }}
            </button>
          </div>
        </RouterLink>
      </div>
    </section>

    <section class="recent">
      <h2>{{ t('volleyball.home.how') }}</h2>
      <ol class="how">
        <li v-for="(s, k) in STEPS" :key="s" class="panel">
          <span class="n">{{ k + 1 }}</span>
          <div class="stack tight">
            <b>{{ t(`volleyball.home.steps.${s}.title`) }}</b>
            <small>{{ t(`volleyball.home.steps.${s}.text`) }}</small>
          </div>
        </li>
      </ol>
    </section>
  </main>
</template>

<style scoped>
.hero {
  padding: 24px 0 4px;
  max-width: 760px;
}
.hero h1 {
  font-size: clamp(28px, 4vw, 42px);
  margin: 6px 0 10px;
}
.lead {
  font-size: 17px;
  margin: 0;
}
.version {
  margin: 8px 0 0;
}
.start {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  padding: 32px 16px;
  text-align: center;
}
.icon {
  color: var(--accent);
}
.start-title {
  font-size: 20px;
  font-weight: 700;
}
.actions {
  justify-content: center;
}
.recent {
  margin-top: 20px;
  display: grid;
  gap: 14px;
}
.empty ul {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 4px;
  font-size: 14px;
  color: var(--muted);
}
.match {
  color: inherit;
  transition: border-color 0.15s;
}
.match:hover {
  border-color: var(--accent);
}
.board {
  display: grid;
  gap: 4px;
}
.side {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
}
.team {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.set {
  min-width: 26px;
  text-align: right;
  font-size: 18px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.how {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr));
}
.how li {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  padding: 14px;
}
.how .n {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  flex: none;
  font-weight: 700;
  font-size: 13px;
  color: var(--accent);
  border: 1px solid var(--accent);
}
</style>
