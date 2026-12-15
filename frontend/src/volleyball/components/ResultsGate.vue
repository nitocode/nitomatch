<script setup lang="ts">
// What a tab shows instead of the results while there are none: the match is not analysed yet (with the way to
// the analysis), the results are being read, or the server said why it has none. With results, the default slot.
import { useI18n } from 'vue-i18n'
import type { MatchInfo } from '../lib/api'
import { useResults } from '../lib/results'

defineProps<{ match: string; info: MatchInfo }>()
const { t } = useI18n()
const { doc, error } = useResults()
</script>

<template>
  <p v-if="info.status !== 'analysed'" class="notice warn">
    {{ t('volleyball.needAnalysis') }}
    <RouterLink :to="{ name: 'volleyball-match', params: { id: match, tab: 'analysis' } }">
      {{ t('volleyball.toAnalysis') }} →
    </RouterLink>
  </p>
  <p v-else-if="error && !doc" class="error-box">{{ error }}</p>
  <p v-else-if="!doc" class="muted">{{ t('volleyball.loading') }}</p>
  <slot v-else :doc="doc" />
</template>
