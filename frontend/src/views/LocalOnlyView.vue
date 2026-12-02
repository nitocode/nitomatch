<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import SportIcon from '../components/SportIcon.vue'
import type { SportId } from '../lib/sports'

const { t } = useI18n()
const route = useRoute()
const sport = computed(() => (route.meta.sport as SportId | undefined) ?? 'badminton')
</script>

<template>
  <main class="container">
    <section class="panel hud box">
      <SportIcon :id="sport" :size="56" />
      <h1>{{ t('local.title') }}</h1>
      <p class="muted">{{ t('local.text') }}</p>
      <div class="ctas">
        <RouterLink to="/docs" class="btn primary">{{ t('local.install') }}</RouterLink>
        <RouterLink to="/demo" class="btn">{{ t('local.demo') }}</RouterLink>
      </div>
    </section>
  </main>
</template>

<style scoped>
.box {
  max-width: 640px;
  margin: 48px auto;
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 14px;
  padding: 36px 24px;
}
.box svg {
  color: var(--accent-2);
}
h1 {
  font-size: 28px;
}
p {
  margin: 0;
}
.ctas {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  justify-content: center;
}
</style>
