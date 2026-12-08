<script setup lang="ts">
// The match as one file, to carry it to another computer that has NitoMatch: its preparation (to analyse it
// there, on a faster machine), its results (to look at them), or the whole analysis (to keep working on it). The
// videos are never in the file: they travel on their own and are found by name.
import { onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type BundleKind } from '../lib/api'

const props = defineProps<{ match: string }>()
const { t } = useI18n()
const open = ref(false)
const analysed = ref(false)
const KINDS: BundleKind[] = ['setup', 'results', 'analysis']

onMounted(async () => {
  try {
    analysed.value = (await api.match(props.match)).results
  } catch {
    /* the page says what is wrong */
  }
})
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack">
        <h3>{{ t('football.exchange.title') }}</h3>
        <small>{{ t('football.exchange.help') }}</small>
      </div>
      <button class="btn ghost sm" @click="open = !open">
        {{ open ? t('football.fold') : t('football.exchange.show') }}
      </button>
    </header>
    <template v-if="open">
      <div class="kinds">
        <div v-for="k in KINDS" :key="k" class="kind" :class="{ off: k !== 'setup' && !analysed }">
          <div class="stack tight">
            <b>{{ t(`football.exchange.${k}.label`) }}</b>
            <small>{{
              k !== 'setup' && !analysed ? t('football.exchange.notAnalysed') : t(`football.exchange.${k}.text`)
            }}</small>
          </div>
          <!-- a link the browser downloads: a whole analysis is hundreds of megabytes, never held in the page -->
          <a v-if="k === 'setup' || analysed" class="btn sm" :href="api.bundleUrl(match, k)" download
            >⬇ {{ t('football.export.download') }}</a
          >
          <button v-else class="btn sm" disabled>⬇ {{ t('football.export.download') }}</button>
        </div>
      </div>
      <small class="muted">{{ t('football.exchange.videos') }}</small>
      <small class="muted">{{ t('football.exchange.wait') }}</small>
    </template>
  </section>
</template>

<style scoped>
.kinds {
  display: grid;
  gap: 8px;
}
.kind {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
.kind.off {
  opacity: 0.6;
}
.tight {
  gap: 2px;
}
</style>
