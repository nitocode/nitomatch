<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Match } from '../lib/api'

const props = defineProps<{ match: Match }>()
defineEmits<{ watch: [t: number] }>()
const { t } = useI18n()
const sides = [0, 1] as const
const metrics = ['moving', 'depth_cm', 'lateral_cm'] as const
const players = computed(() =>
  sides.map((side) => ({
    side,
    f: props.match.stats[side].footwork,
  })),
)
function scale(metric: (typeof metrics)[number]) {
  if (metric === 'moving') return 100
  return Math.max(1, ...players.value.map(({ f }) => f?.[metric] ?? 0))
}
</script>

<template>
  <section class="feet">
    <p>{{ t('tt.feet.method') }}</p>
    <div class="players">
      <article v-for="{ side, f } in players" :key="side" :style="{ '--accent': 'var(--side-' + side + ')' }">
        <h3>{{ match.names[side] }}</h3>

        <template v-if="f">
          <small>{{ t('tt.feet.count', { n: f.n }) }}</small>
          <div v-for="metric in metrics" :key="metric" class="metric">
            <span>{{ t('tt.feet.' + metric) }}</span>
            <strong>{{ f[metric] }} {{ metric === 'moving' ? '%' : 'cm' }}</strong>
            <div class="track">
              <div :style="{ width: (f[metric] / scale(metric)) * 100 + '%' }" />
            </div>
          </div>
          <p v-if="f.n < 5">{{ t('tt.feet.few') }}</p>
          <p v-else>
            {{ t('tt.feet.' + (f.moving < 25 ? 'ready' : f.depth_cm < f.lateral_cm ? 'depth' : 'width')) }}
          </p>
          <button type="button" class="btn" @click="$emit('watch', f.review_s)">▶ {{ t('tt.feet.watch') }}</button>
        </template>
        <p v-else>{{ t('tt.feet.empty') }}</p>
      </article>
    </div>
    <small>{{ t('tt.feet.note') }}</small>
  </section>
</template>

<style scoped>
.feet {
  display: grid;
  gap: 1rem;
  line-height: 1.5;
}
.players {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 17rem), 1fr));
  gap: 1rem;
}
article {
  border: 1px solid var(--line);
  border-top: 3px solid var(--accent);
  border-radius: var(--radius);
  padding: 1rem;
  overflow-wrap: anywhere;
}
h3 {
  margin: 0;
}
.metric {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 0.4rem;
  margin: 1rem 0;
}
.track {
  grid-column: span 2;
  background: var(--line);
  border-radius: 1rem;
}
.track div {
  height: 0.4rem;
  border-radius: inherit;
  background: var(--accent);
}
</style>
