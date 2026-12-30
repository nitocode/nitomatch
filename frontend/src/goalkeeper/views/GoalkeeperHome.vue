<script setup lang="ts">
// The goalkeeper home: start a new session, and the owner's sessions, each with where it stands and its few
// figures.
import { onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import SportIcon from '../../components/SportIcon.vue'
import { longDate } from '../../football/lib/format'
import '../../football/football.css'
import { api, type Session } from '../lib/api'
import { percent } from '../lib/format'
import SportSwitch from '../../components/SportSwitch.vue'

const { t } = useI18n()
const sessions = ref<Session[] | null>(null)
const gpu = ref<string | null | undefined>(undefined)
const error = ref('')
let timer: number | undefined

async function refresh() {
  try {
    sessions.value = await api.sessions()
    error.value = ''
  } catch (e) {
    error.value = (e as Error).message
  }
  clearTimeout(timer)
  timer = window.setTimeout(refresh, (sessions.value || []).some((s) => s.job) ? 3000 : 15000)
}

async function remove(session: Session) {
  if (!confirm(t('goalkeeper.home.confirmDelete', { name: session.name }))) return
  await api.remove(session.id).catch((e) => alert((e as Error).message))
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

const STEPS = ['film', 'create', 'analyse', 'check', 'progress']
const tabOf = (s: Session) => (s.status === 'analysed' ? (s.summary?.unknown ? 'video' : 'results') : 'analysis')
</script>

<template>
  <main class="container fb">
    <SportSwitch :current="'goalkeeper'" />
    <section class="hero">
      <div class="kicker">{{ t('goalkeeper.home.kicker') }}</div>
      <h1>{{ t('goalkeeper.home.title') }}</h1>
      <p class="muted lead">{{ t('goalkeeper.home.subtitle') }}</p>
    </section>

    <section class="panel hud start">
      <SportIcon id="goalkeeper" :size="44" class="icon" />
      <div class="start-title">{{ t('goalkeeper.home.start') }}</div>
      <div class="muted small">{{ t('goalkeeper.home.startHelp') }}</div>
      <div class="row actions">
        <RouterLink class="btn primary" :to="{ name: 'goalkeeper-new' }">{{ t('goalkeeper.home.new') }}</RouterLink>
      </div>
      <div v-if="gpu !== undefined" class="muted small">
        {{ gpu ? t('football.home.gpu', { gpu }) : t('football.home.noGpu') }}
      </div>
    </section>

    <section class="recent">
      <h2>{{ t('goalkeeper.home.sessions') }}</h2>
      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-else-if="!sessions" class="muted">{{ t('football.loading') }}</p>
      <p v-else-if="!sessions.length" class="muted">{{ t('goalkeeper.home.empty') }}</p>
      <div v-else class="cards">
        <RouterLink
          v-for="s in sessions"
          :key="s.id"
          class="panel session"
          :to="{ name: 'goalkeeper-session', params: { id: s.id, tab: tabOf(s) } }"
        >
          <header>
            <div class="stack tight">
              <h3>{{ s.name }}</h3>
              <small>
                {{ longDate(s.date) || t('football.noDate') }}
                <template v-if="s.goalkeeper"> · {{ s.goalkeeper }}</template>
                <template v-if="s.goal"> · {{ t(`goalkeeper.goals.${s.goal}.name`) }}</template>
              </small>
            </div>
            <span v-if="s.job" class="badge processing">{{ t('goalkeeper.home.running') }}</span>
            <span v-else-if="s.status === 'analysed'" class="badge done">{{ t('goalkeeper.home.ready') }}</span>
            <span v-else class="badge queued">{{ t('goalkeeper.home.toAnalyse') }}</span>
          </header>
          <div v-if="s.summary" class="figures">
            <div>
              <b>{{ s.summary.saves }}</b><small>{{ t('goalkeeper.stat.saves', s.summary.saves) }}</small>
            </div>
            <div>
              <b>{{ s.summary.goals }}</b><small>{{ t('goalkeeper.stat.goals', s.summary.goals) }}</small>
            </div>
            <div>
              <b>{{ percent(s.summary.save_rate) }}</b><small>{{ t('goalkeeper.stat.saveRate') }}</small>
            </div>
            <div v-if="s.summary.unknown">
              <b class="warn">{{ s.summary.unknown }}</b><small>{{ t('goalkeeper.stat.toConfirm') }}</small>
            </div>
          </div>
          <div class="spread">
            <span class="go"
              >{{
                t(
                  s.status !== 'analysed'
                    ? 'goalkeeper.home.goAnalyse'
                    : s.summary?.unknown
                      ? 'goalkeeper.home.goCheck'
                      : 'goalkeeper.home.goResults',
                )
              }}
              →</span
            >
            <button class="btn sm ghost danger" :disabled="!!s.job" @click.prevent.stop="remove(s)">
              {{ t('home.delete') }}
            </button>
          </div>
        </RouterLink>
      </div>
    </section>

    <section class="recent">
      <h2>{{ t('goalkeeper.home.how') }}</h2>
      <ol class="how">
        <li v-for="(s, k) in STEPS" :key="s" class="panel">
          <span class="n">{{ k + 1 }}</span>
          <div class="stack tight">
            <b>{{ t(`goalkeeper.home.steps.${s}.title`) }}</b>
            <small>{{ t(`goalkeeper.home.steps.${s}.text`) }}</small>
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
.session {
  color: inherit;
  transition: border-color 0.15s;
}
.session:hover {
  border-color: var(--accent);
}
.figures {
  display: flex;
  gap: 18px;
  flex-wrap: wrap;
}
.figures div {
  display: grid;
}
.figures b {
  font-size: 22px;
  font-variant-numeric: tabular-nums;
}
.figures b.warn {
  color: var(--orange);
}
.go {
  color: var(--accent);
  font-weight: 600;
  font-size: 14px;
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
.tight {
  gap: 3px;
}
</style>
