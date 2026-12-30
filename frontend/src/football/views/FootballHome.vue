<script setup lang="ts">
// The football home: start a new match, bring one in from another computer, and the owner's matches, each with
// where it stands and what to do next.
import { onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import ImportMatch from '../components/ImportMatch.vue'
import MatchList from '../components/MatchList.vue'
import { api, isRunning, type MatchInfo } from '../lib/api'
import '../football.css'
import SportSwitch from '../../components/SportSwitch.vue'

const { t } = useI18n()
const router = useRouter()
const matches = ref<MatchInfo[] | null>(null)
const gpu = ref<string | null | undefined>(undefined)
const error = ref('')
let timer: number | undefined

async function refresh() {
  try {
    matches.value = await api.matches()
    error.value = ''
  } catch (e) {
    error.value = (e as Error).message
  }
  // a running analysis moves: look again soon; otherwise now and then (a match made in another tab)
  clearTimeout(timer)
  timer = window.setTimeout(refresh, (matches.value || []).some((m) => isRunning(m.job)) ? 3000 : 15000)
}

async function remove(match: MatchInfo) {
  if (!confirm(t('football.home.confirmDelete', { name: match.name }))) return
  await api.remove(match.id).catch((e) => alert((e as Error).message))
  refresh()
}

onMounted(() => {
  refresh()
  // slower (it looks at the graphics card): not awaited
  api
    .state()
    .then((s) => (gpu.value = s.gpu))
    .catch(() => {})
})
onUnmounted(() => clearTimeout(timer))

const STEPS = ['film', 'create', 'calibrate', 'analyse', 'name', 'share']
</script>

<template>
  <main class="container fb">
    <SportSwitch :current="'football'" />
    <section class="hero">
      <div class="kicker">{{ t('football.home.kicker') }}</div>
      <h1>{{ t('football.home.title') }}</h1>
      <p class="muted lead">{{ t('football.home.subtitle') }}</p>
    </section>

    <section class="panel hud start">
      <svg viewBox="0 0 24 24" width="40" height="40" aria-hidden="true" class="icon">
        <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.8" />
        <path
          d="m12 7.5 4 2.9-1.5 4.7h-5L8 10.4z"
          fill="none"
          stroke="currentColor"
          stroke-width="1.6"
          stroke-linejoin="round"
        />
        <path
          d="M12 3v4.5M3.6 9.6 8 10.4M5.5 18.3l4-3.2M18.5 18.3l-4-3.2M20.4 9.6 16 10.4"
          fill="none"
          stroke="currentColor"
          stroke-width="1.6"
          stroke-linecap="round"
        />
      </svg>
      <div class="start-title">{{ t('football.home.start') }}</div>
      <div class="muted small">{{ t('football.home.startHelp') }}</div>
      <div class="row actions">
        <RouterLink class="btn primary" :to="{ name: 'football-new' }">{{ t('football.home.new') }}</RouterLink>
        <ImportMatch @imported="(id) => router.push({ name: 'football-match', params: { id } })" />
      </div>
      <div v-if="gpu !== undefined" class="muted small">
        {{ gpu ? t('football.home.gpu', { gpu }) : t('football.home.noGpu') }}
      </div>
    </section>

    <section class="recent">
      <h2>{{ t('football.home.matches') }}</h2>
      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-else-if="!matches" class="muted">{{ t('football.loading') }}</p>
      <p v-else-if="!matches.length" class="muted">{{ t('football.home.empty') }}</p>
      <MatchList v-else :matches="matches" @remove="remove" />
    </section>

    <section class="recent">
      <h2>{{ t('football.home.how') }}</h2>
      <ol class="how">
        <li v-for="(s, k) in STEPS" :key="s" class="panel">
          <span class="n">{{ k + 1 }}</span>
          <div class="stack tight">
            <b
              >{{ t(`football.home.steps.${s}.title`) }} <small>· {{ t(`football.home.steps.${s}.time`) }}</small></b
            >
            <small>{{ t(`football.home.steps.${s}.text`) }}</small>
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
