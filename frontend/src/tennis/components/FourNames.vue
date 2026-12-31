<script setup lang="ts">
// The names of the four players, pair by pair.
import { useI18n } from 'vue-i18n'
import type { Four } from '../lib/four'

const four = defineModel<Four>({ required: true })
const { t } = useI18n()
</script>

<template>
  <small>{{ t('tennis.padel.pairsHelp') }}</small>
  <div class="two">
    <div
      v-for="(side, k) in ['A', 'B']"
      :key="side"
      class="stack"
      role="group"
      :aria-label="t('tennis.padel.pair', { side })"
    >
      <strong>{{ t('tennis.padel.pair', { side }) }}</strong>
      <label class="field">{{ t('tennis.padel.one') }}<input v-model="four[k][0]" maxlength="40" /></label>
      <label class="field">{{ t('tennis.padel.two') }}<input v-model="four[k][1]" maxlength="40" /></label>
    </div>
  </div>
</template>
