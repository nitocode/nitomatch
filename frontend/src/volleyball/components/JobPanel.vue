<script setup lang="ts">
// A job as it runs (the analysis, a video being made): how far it is, its steps one by one, why it failed, its
// log on request. The page that shows it starts and stops the job.
import { timeLeft } from '../../lib/left'
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { isRunning, share, type Job } from '../lib/api'
import { duration } from '../lib/format'

const props = defineProps<{ job: Job | null }>()
const { t } = useI18n()
const showLog = ref(false)
const running = computed(() => isRunning(props.job))
const done = computed(() => share(props.job))
</script>

<template>
  <div v-if="job" class="stack">
    <div v-if="running" class="progress"><div :style="{ width: `${Math.round(done * 100)}%` }"></div></div>
    <b v-if="timeLeft(job.left, t)" role="status">{{ timeLeft(job.left, t) }}</b>
    <ol class="steps">
      <li v-for="(s, k) in job.steps" :key="k" :class="s.state">
        <span class="mark" aria-hidden="true">{{ s.state === 'done' ? '✓' : s.state === 'failed' ? '!' : k + 1 }}</span>
        <span class="label">{{ s.label }}</span>
        <small v-if="s.state === 'running' && s.progress != null">{{ Math.round(s.progress * 100) }} %</small>
        <small v-else-if="s.duration_s != null && s.state !== 'waiting'">{{ duration(s.duration_s) }}</small>
      </li>
    </ol>
    <p v-if="job.state === 'failed'" class="error-box">{{ job.error || t('volleyball.job.failed') }}</p>
    <p v-else-if="job.state === 'cancelled'" class="notice warn">{{ t('volleyball.job.cancelled') }}</p>
    <button v-if="job.log.length" class="btn ghost sm log-btn" type="button" @click="showLog = !showLog">
      {{ t(showLog ? 'volleyball.job.hideLog' : 'volleyball.job.showLog') }}
    </button>
    <pre v-if="showLog" class="log">{{ job.log.join('\n') }}</pre>
  </div>
</template>

<style scoped>
.steps {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}
.steps li {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--muted);
}
.steps .mark {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  font-size: 12px;
  font-weight: 700;
  border: 1px solid var(--line);
  flex: none;
}
.steps .label {
  flex: 1;
}
.steps li.running {
  color: var(--text);
}
.steps li.running .mark {
  border-color: var(--accent);
  color: var(--accent);
}
.steps li.done .mark {
  border-color: var(--accent-2);
  color: var(--accent-2);
}
.steps li.failed .mark,
.steps li.cancelled .mark {
  border-color: var(--danger);
  color: var(--danger);
}
.log-btn {
  justify-self: start;
}
</style>
