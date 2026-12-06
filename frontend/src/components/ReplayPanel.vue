<script setup lang="ts">
/** "3D replay" tab: pick a point (or any moment), build its 3D scene, explore it. */
import { computed, defineAsyncComponent, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { fmtDuration, type Stats } from '../lib/api'
import type { ReplayRequest, ReplayScene } from '../lib/replay'

const Replay3D = defineAsyncComponent(() => import('./Replay3D.vue'))

const props = defineProps<{ stats: Stats; load: (t0: number, t1: number) => Promise<ReplayScene> }>()
const request = defineModel<ReplayRequest | null>('request', { default: null })
const { t } = useI18n()

const rallies = computed(() => props.stats.events?.rallies ?? [])
const teamColor = (side: number) => props.stats.players.find((p) => p.side === side)?.color ?? '#888'
const teamName = (side: number) => props.stats.teams.find((tm) => tm.side === side)?.name ?? ''
const scene = ref<ReplayScene | null>(null)
const loading = ref(false)
const error = ref('')
const t0 = ref(0)
const t1 = ref(0)
const MAX_SPAN = 90

async function generate() {
  if (t1.value - t0.value < 0.5) return
  loading.value = true
  error.value = ''
  try {
    scene.value = await props.load(t0.value, Math.min(t1.value, t0.value + MAX_SPAN))
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    loading.value = false
  }
}

function pick(index: number) {
  const r = rallies.value.find((x) => x.index === index)
  if (r) request.value = { t0: Math.max(0, r.start_t - 1), t1: r.end_t + 1.5, rally: r.index }
}

watch(
  request,
  (r) => {
    if (!r) {
      if (rallies.value.length && !scene.value) pick(rallies.value[0].index)
      return
    }
    t0.value = Math.round(r.t0 * 10) / 10
    t1.value = Math.round(r.t1 * 10) / 10
    generate()
  },
  { immediate: true },
)
</script>

<template>
  <div class="replay">
    <div class="panel hud intro">
      <div>
        <h3>{{ t('replay.title') }}</h3>
        <p class="small muted">{{ t('replay.help') }}</p>
      </div>
      <div class="range">
        <label class="small"
          >{{ t('replay.from') }}<input v-model.number="t0" type="number" min="0" step="0.5"
        /></label>
        <label class="small">{{ t('replay.to') }}<input v-model.number="t1" type="number" min="0" step="0.5" /></label>
        <button class="btn primary sm" :disabled="loading || t1 - t0 < 0.5" @click="generate">
          {{ t('replay.generate') }}
        </button>
      </div>
    </div>

    <div class="layout">
      <ol class="points panel">
        <li v-for="r in rallies" :key="r.key">
          <button :class="{ on: request?.rally === r.index }" @click="pick(r.index)">
            <span class="n">{{ r.index + 1 }}</span>
            <span class="tm small muted">{{ fmtDuration(r.start_t) }}</span>
            <span class="w" :style="{ '--c': r.winner_side >= 0 ? teamColor(r.winner_side) : 'var(--line)' }">
              {{ r.winner_side >= 0 ? teamName(r.winner_side) : '—' }}
            </span>
            <span class="small muted">{{ t('rallies.reason.' + r.reason) }}</span>
            <span class="sc small">{{ r.score_after[0] }}-{{ r.score_after[1] }}</span>
          </button>
        </li>
      </ol>
      <div class="viewer">
        <div v-if="loading" class="panel state">
          <span class="spinner" />
          <span>{{ t('replay.loading') }}</span>
          <span class="small muted">{{ t('replay.loadingFirst') }}</span>
        </div>
        <div v-else-if="error" class="error-box">{{ error }}</div>
        <Replay3D v-if="scene && !loading" :scene="scene" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.replay {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.intro {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 12px 24px;
  align-items: flex-end;
}
.intro h3 {
  font-size: 18px;
}
.intro p {
  margin: 4px 0 0;
  max-width: 640px;
}
.range {
  display: flex;
  align-items: flex-end;
  gap: 8px;
}
.range label {
  display: flex;
  flex-direction: column;
  gap: 2px;
  color: var(--muted);
}
.range input {
  width: 92px;
  min-height: 32px;
  padding: 0 8px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: #0b1520;
  color: var(--text);
  font: inherit;
}
.layout {
  display: grid;
  grid-template-columns: 260px minmax(0, 1fr);
  gap: 14px;
  align-items: start;
}
.points {
  list-style: none;
  margin: 0;
  padding: 6px;
  max-height: 560px;
  overflow-y: auto;
  display: grid;
  gap: 2px;
}
.points button {
  width: 100%;
  display: grid;
  grid-template-columns: 24px 40px 1fr auto;
  grid-template-areas: 'n tm w sc' 'n tm r sc';
  align-items: center;
  gap: 0 8px;
  padding: 6px 8px;
  border: 1px solid transparent;
  border-radius: var(--radius);
  background: transparent;
  color: var(--text);
  font: inherit;
  text-align: left;
  cursor: pointer;
}
.points button:hover {
  background: var(--panel-2);
}
.points button.on {
  border-color: var(--accent);
  background: rgba(79, 216, 255, 0.08);
}
.n {
  grid-area: n;
  font-weight: 700;
  color: var(--muted);
}
.tm {
  grid-area: tm;
}
.w {
  grid-area: w;
  font-weight: 600;
  font-size: 14px;
  border-left: 3px solid var(--c);
  padding-left: 6px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.points .muted:not(.tm) {
  grid-area: r;
  padding-left: 9px;
}
.sc {
  grid-area: sc;
  font-weight: 700;
}
.viewer {
  min-width: 0;
}
.state {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  padding: 60px 20px;
  text-align: center;
}
.spinner {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  border: 3px solid rgba(79, 216, 255, 0.25);
  border-top-color: var(--accent);
  animation: spin 0.8s linear infinite;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
@media (max-width: 900px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .points {
    max-height: 220px;
  }
}
</style>
