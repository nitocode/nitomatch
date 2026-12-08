<script setup lang="ts">
// The owner's matches, each with its five steps and the next thing to do.
import { useI18n } from 'vue-i18n'
import type { MatchInfo } from '../lib/api'
import { longDate } from '../lib/format'
import { progress } from '../lib/progress'

defineProps<{ matches: MatchInfo[] }>()
const emit = defineEmits<{ remove: [match: MatchInfo] }>()
const { t } = useI18n()
</script>

<template>
  <div class="cards">
    <RouterLink
      v-for="m in matches"
      :key="m.id"
      class="panel match"
      :to="{ name: 'football-match', params: { id: m.id, tab: m.error ? 'analysis' : progress(m).action.tab } }"
    >
      <header>
        <div class="stack">
          <h3>{{ m.name }}</h3>
          <small v-if="!m.error"
            >{{ longDate(m.date) || t('football.noDate') }} ·
            {{ t('football.nCameras', m.cameras?.length || 0) }}</small
          >
        </div>
        <span v-if="!m.error && progress(m).running" class="badge processing">
          {{ t('football.list.running', { pct: Math.round((progress(m).share ?? 0) * 100) }) }}
        </span>
        <span v-else-if="m.results" class="badge done">{{ t('football.list.ready') }}</span>
      </header>
      <p v-if="m.error" class="error-box">{{ m.error }}</p>
      <template v-else>
        <ol class="mini-steps" :aria-label="t('football.list.steps', { n: progress(m).count })">
          <li v-for="s in progress(m).steps" :key="s.id" :class="{ done: s.done, next: progress(m).next?.id === s.id }">
            <span class="bar"></span>
            <small
              >{{ t(`football.steps.${s.id}`) }}<template v-if="s.detail">&nbsp;{{ s.detail }}</template></small
            >
          </li>
        </ol>
        <div class="spread">
          <span class="go">{{ t(`football.next.${progress(m).action.what}`) }} →</span>
          <button class="btn sm ghost danger" :disabled="progress(m).running" @click.prevent.stop="emit('remove', m)">
            {{ t('home.delete') }}
          </button>
        </div>
      </template>
    </RouterLink>
  </div>
</template>

<style scoped>
.match {
  color: inherit;
  transition: border-color 0.15s;
}
.match:hover {
  border-color: var(--accent);
}
.mini-steps {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 6px;
}
.mini-steps li {
  display: grid;
  gap: 4px;
  min-width: 0;
}
.mini-steps small {
  font-size: 11px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.mini-steps .bar {
  height: 5px;
  border-radius: 99px;
  background: var(--panel-2);
  border: 1px solid var(--line);
}
.mini-steps li.done .bar {
  background: var(--accent-2);
  border-color: transparent;
}
.mini-steps li.next .bar {
  background: rgba(79, 216, 255, 0.35);
}
.mini-steps li.next small {
  color: var(--text);
  font-weight: 600;
}
.go {
  font-weight: 600;
  color: var(--accent);
  font-size: 14px;
}
</style>
