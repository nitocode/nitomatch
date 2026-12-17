<script setup lang="ts">
/** On a sport's upload screen: every sport that can be analysed, the one of the page highlighted. */
import { useI18n } from 'vue-i18n'
import SportIcon from './SportIcon.vue'
import { AVAILABLE, type SportId } from '../lib/sports'

defineProps<{ current: SportId }>()
const { t } = useI18n()
</script>

<template>
  <nav class="sport-switch" :aria-label="t('nav.chooseSport')">
    <RouterLink
      v-for="s in AVAILABLE"
      :key="s.id"
      :to="s.route"
      class="pill"
      :class="{ on: current === s.id }"
      :aria-current="current === s.id ? 'page' : undefined"
    >
      <SportIcon :id="s.id" :size="18" />
      <span>{{ t(`sports.${s.id}.name`) }}</span>
    </RouterLink>
  </nav>
</template>

<style scoped>
.sport-switch {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 4px 0 18px;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border: 1px solid var(--line);
  border-radius: 99px;
  color: var(--muted);
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
}
.pill:hover {
  color: var(--text);
  border-color: rgba(255, 255, 255, 0.25);
}
.pill.on {
  color: var(--accent-2);
  border-color: rgba(92, 242, 166, 0.45);
  background: rgba(92, 242, 166, 0.08);
}
</style>
