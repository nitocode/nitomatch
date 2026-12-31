<script setup lang="ts">
// The names and the racket hands of the four players, pair by pair.
import { useI18n } from 'vue-i18n'
import type { Four, FourHands } from '../lib/four'
import PadelPlayer from './PadelPlayer.vue'

const four = defineModel<Four>({ required: true })
const hands = defineModel<FourHands>('hands', { required: true })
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
      <PadelPlayer
        v-for="(which, n) in ['one', 'two']"
        :key="which"
        v-model:name="four[k][n]"
        v-model:hand="hands[k][n]"
        :label="t(`tennis.padel.${which}`)"
      />
    </div>
  </div>
  <small>{{ t('tennis.padel.handHelp') }}</small>
</template>
