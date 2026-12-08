<script setup lang="ts">
// A load that takes a while (the player pictures, the doubtful cases are cut from the video on this computer): a
// ball rolling on a bar, what is being done, that it takes about a minute, and the seconds gone by.
import { onBeforeUnmount, ref } from 'vue'
import { useI18n } from 'vue-i18n'

defineProps<{ label: string }>()
const { t } = useI18n()
const seconds = ref(0)
const timer = setInterval(() => seconds.value++, 1000)
onBeforeUnmount(() => clearInterval(timer))
</script>

<template>
  <div class="slow" role="status" aria-live="polite">
    <div class="track" aria-hidden="true">
      <span class="ball" />
    </div>
    <div class="text">
      <strong>{{ label }}</strong>
      <span class="muted small">
        {{ t('football.slowLoading') }}
        <span v-if="seconds >= 3" class="elapsed">· {{ t('football.elapsed', { s: seconds }) }}</span>
      </span>
    </div>
  </div>
</template>

<style scoped>
.slow {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 16px 18px;
  border: 1px solid var(--line, rgba(255, 255, 255, 0.1));
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.03);
  max-width: 560px;
}
.track {
  position: relative;
  flex: none;
  width: 120px;
  height: 6px;
  border-radius: 3px;
  background: linear-gradient(90deg, #1d6a3f, #2f8f57, #1d6a3f);
  background-size: 200% 100%;
  animation: grass 2.4s linear infinite;
}
.ball {
  position: absolute;
  top: -6px;
  left: 0;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background:
    radial-gradient(circle at 50% 50%, #111 0 3px, transparent 3.5px),
    radial-gradient(circle at 20% 30%, #111 0 2px, transparent 2.5px),
    radial-gradient(circle at 80% 30%, #111 0 2px, transparent 2.5px),
    radial-gradient(circle at 30% 85%, #111 0 2px, transparent 2.5px),
    radial-gradient(circle at 75% 85%, #111 0 2px, transparent 2.5px),
    #f5f5f5;
  box-shadow: 0 2px 4px rgba(0, 0, 0, 0.5);
  animation: roll 1.6s ease-in-out infinite alternate;
}
.text {
  display: grid;
  gap: 2px;
}
.elapsed {
  font-variant-numeric: tabular-nums;
}
@keyframes roll {
  from {
    left: 0;
    transform: rotate(0deg);
  }
  to {
    left: calc(100% - 18px);
    transform: rotate(540deg);
  }
}
@keyframes grass {
  to {
    background-position: -200% 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .ball,
  .track {
    animation: none;
  }
}
</style>
