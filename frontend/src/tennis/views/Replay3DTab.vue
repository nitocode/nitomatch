<script setup lang="ts">
// "3D replay": the points on the left, the one chosen rebuilt in 3D by the server (replay.py) and played by the
// replay all the sports share (components/Replay3D.vue).
import { computed, defineAsyncComponent, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { ReplayScene } from '../../lib/replay'
import { racketApi, clock, type Match } from '../lib/api'

const api = racketApi(false) // tennis only

const Replay3D = defineAsyncComponent(() => import('../../components/Replay3D.vue'))

const props = defineProps<{ id: string; match: Match }>()
const { t } = useI18n()
const which = ref(0)
const scene = ref<ReplayScene | null>(null)
const loading = ref(false)
const error = ref('')
let turn = 0

const rows = computed(() =>
  props.match.points.map((p) => ({
    at: clock(p.t0),
    winner: props.match.names[p.winner] ?? '–',
    side: p.winner,
    how: t(`tennis.how.${p.how}`),
    score: p.score_before.labels.join('-'),
  })),
)

watch(
  [which, () => props.match],
  async () => {
    const n = ++turn
    error.value = ''
    // a correction may leave fewer points
    which.value = Math.min(which.value, Math.max(0, props.match.points.length - 1))
    if (!props.match.points.length) return
    loading.value = true
    try {
      const got = await api.replay(props.id, which.value)
      if (n === turn) scene.value = got
    } catch (e) {
      if (n === turn) error.value = (e as Error).message
    } finally {
      if (n === turn) loading.value = false
    }
  },
  { immediate: true },
)
</script>

<template>
  <section class="panel">
    <h2>{{ t('tennis.replay3d.title') }}</h2>
    <small>{{ t('tennis.replay3d.help') }}</small>
    <div class="layout">
      <ol class="points" :aria-label="t('tennis.replay3d.points')">
        <li v-for="(r, i) in rows" :key="i">
          <button :class="{ on: i === which }" :aria-pressed="i === which" @click="which = i">
            <span class="n">{{ i + 1 }}</span>
            <span class="who" :class="`side${r.side}`">{{ r.winner }}</span>
            <span class="score">{{ r.score }}</span>
            <small>{{ r.at }} · {{ r.how }}</small>
          </button>
        </li>
      </ol>
      <div class="viewer" :aria-busy="loading">
        <p v-if="error" class="error-box">{{ error }}</p>
        <p v-else-if="loading && !scene">{{ t('tennis.replay3d.loading') }}</p>
        <Replay3D v-if="scene && !error" :scene="scene" :class="{ waiting: loading }" />
      </div>
    </div>
  </section>
</template>

<style scoped>
.layout {
  display: grid;
  gap: 14px;
  grid-template-columns: 230px minmax(0, 1fr);
  align-items: start;
}
.points {
  list-style: none;
  margin: 0;
  padding: 0;
  max-height: 640px;
  overflow-y: auto;
  display: grid;
  gap: 2px;
}
.points button {
  width: 100%;
  display: grid;
  grid-template-columns: 24px minmax(0, 1fr) auto;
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
  color: var(--muted);
  font-weight: 700;
}
.who {
  font-weight: 600;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.side0 {
  color: #4fd8ff;
}
.side1 {
  color: #b48cff;
}
.score {
  font-weight: 700;
}
.points small {
  grid-column: 2 / -1;
}
.waiting {
  opacity: 0.5;
}
@media (max-width: 900px) {
  .layout {
    grid-template-columns: minmax(0, 1fr);
  }
  .points {
    max-height: 200px;
  }
}
</style>
