<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import SiteFooter from './components/SiteFooter.vue'
import { api } from './lib/api'
import { BETA, REPO_URL, SITE } from './lib/site'
import { AVAILABLE, lastSport, shownSport, type SportId } from './lib/sports'
import { LANGS, setLang, type Lang } from './i18n'

const { t, locale } = useI18n()
const route = useRoute()
const health = ref<{ gpu: boolean; device: string } | null>(null)
const offline = ref(false)
const inApp = computed(() => !!route.meta.app)
/** the sport of the page shown, inside the app */
const sport = computed(() => shownSport.value ?? (route.meta.sport as SportId | undefined) ?? null)
// where "Open the app" goes: the sport used last on this browser (read when the page changes)
const appRoute = computed(() => (route.path ? lastSport().route : '/badminton'))

// The GPU badge only matters inside the analysis app, and there is no server on the website.
// The server takes several seconds to start (it loads PyTorch) and the page is often open
// before it answers: it is asked again until it does, so that "offline" never stays for good.
const RETRY_MS = 3000
let retry: number | undefined

async function checkServer() {
  clearTimeout(retry)
  if (!inApp.value || SITE || health.value) return
  try {
    health.value = await api.health()
    offline.value = false
  } catch {
    offline.value = true
    retry = window.setTimeout(checkServer, RETRY_MS)
  }
}

watch(inApp, checkServer, { immediate: true })
onBeforeUnmount(() => clearTimeout(retry))
</script>

<template>
  <header class="topbar">
    <div class="topbar-inner">
      <RouterLink to="/" class="brand" :aria-label="t('nav.home')">
        <svg viewBox="0 0 64 64" width="28" height="28" aria-hidden="true">
          <path
            d="M16 50 V20 L44 46 V24"
            fill="none"
            stroke="#4fd8ff"
            stroke-width="6"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
          <circle cx="46" cy="13" r="6" fill="#5cf2a6" />
        </svg>
        <span class="name">NITO<b>MATCH</b></span>
        <span v-if="BETA" class="beta">Beta</span>
      </RouterLink>
      <!-- inside the app: the sport of the page, and the way to the others -->
      <nav v-if="inApp" class="sports" :aria-label="t('nav.sports')">
        <RouterLink v-for="s in AVAILABLE" :key="s.id" :to="s.route" class="sport-tag" :class="{ on: sport === s.id }">
          {{ t(`sports.${s.id}.name`) }}
        </RouterLink>
      </nav>
      <nav class="nav" :aria-label="t('nav.main')">
        <RouterLink to="/#sports" class="hide-sm">{{ t('nav.sports') }}</RouterLink>
        <RouterLink to="/demo">{{ t('nav.demo') }}</RouterLink>
        <RouterLink to="/docs" class="hide-sm">{{ t('nav.docs') }}</RouterLink>
        <a
          :href="REPO_URL"
          target="_blank"
          rel="noopener"
          class="gh"
          :aria-label="t('nav.github')"
          :title="t('nav.github')"
        >
          <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
            <path
              fill="currentColor"
              d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.39-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5Z"
            />
          </svg>
        </a>
      </nav>
      <div class="right">
        <span v-if="inApp && health" class="badge" :class="health.gpu ? 'done' : 'uploaded'" :title="health.device">
          {{ health.gpu ? `${t('app.gpu')} · ${health.device}` : t('app.cpu') }}
        </span>
        <span v-else-if="inApp && offline" class="badge error" :title="t('app.offlineHint')">{{
          t('app.offline')
        }}</span>
        <div class="seg" role="group" :aria-label="t('app.language')">
          <button v-for="l in LANGS" :key="l" :class="{ on: locale === l }" @click="setLang(l as Lang)">
            {{ l.toUpperCase() }}
          </button>
        </div>
        <RouterLink v-if="!inApp" :to="appRoute" class="btn primary sm open-app">{{ t('nav.openApp') }}</RouterLink>
      </div>
    </div>
  </header>
  <RouterView />
  <SiteFooter v-if="!inApp" />
</template>

<style scoped>
.topbar {
  position: sticky;
  top: 0;
  z-index: 10;
  background: rgba(10, 18, 26, 0.85);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line);
}
.topbar-inner {
  max-width: 1280px;
  margin: 0 auto;
  padding: 10px 16px;
  display: flex;
  align-items: center;
  gap: 16px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--text);
  flex: none;
}
.name {
  font-weight: 600;
  font-size: 19px;
  letter-spacing: 0.12em;
}
.name b {
  color: var(--accent);
  font-weight: 700;
}
.beta {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #04121c;
  background: var(--accent);
  border-radius: 4px;
  padding: 1px 6px;
}
.sports {
  display: flex;
  align-items: center;
  gap: 6px;
  /* with many sports the tags scroll sideways rather than push the bar past the screen */
  flex: 0 1 auto;
  min-width: 0;
  overflow-x: auto;
  scrollbar-width: none;
}
.sports::-webkit-scrollbar {
  display: none;
}
.sport-tag {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  border: 1px solid var(--line);
  border-radius: 99px;
  padding: 2px 8px;
  white-space: nowrap;
}
.sport-tag:hover {
  color: var(--text);
}
.sport-tag.on {
  color: var(--accent-2);
  border-color: rgba(92, 242, 166, 0.4);
}
.nav {
  display: flex;
  align-items: center;
  gap: 18px;
  margin-left: 12px;
  flex: none;
}
.nav a {
  color: var(--muted);
  font-weight: 600;
  font-size: 14px;
}
.nav a:hover,
.nav a.router-link-exact-active {
  color: var(--text);
}
.gh {
  display: inline-flex;
}
.right {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-left: auto;
  min-width: 0;
}
/* the name of the graphics card gives way first when the bar is short of room */
.right .badge {
  display: block;
  max-width: 260px;
  min-width: 0;
  flex: 0 1 auto;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.right .seg,
.right .btn {
  flex: none;
}
@media (max-width: 820px) {
  .right .badge {
    display: none;
  }
  /* the sport of the page stays; the others are on the home page */
  .sport-tag:not(.on) {
    display: none;
  }
}
@media (max-width: 640px) {
  /* a phone: the bar has room for the name, the demo and the language only */
  .sports {
    display: none;
  }
}
@media (max-width: 640px) {
  .hide-sm,
  .open-app {
    display: none;
  }
  .nav {
    gap: 14px;
    margin-left: 0;
  }
  .name {
    font-size: 16px;
    letter-spacing: 0.08em;
  }
  .topbar-inner {
    gap: 10px;
  }
}
</style>
