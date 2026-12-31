<script setup lang="ts">
// One of the four players: the name, and the racket hand, which tells a forehand from a backhand.
import { useI18n } from 'vue-i18n'
import type { HandSaid } from '../lib/four'

defineProps<{ label: string }>()
const name = defineModel<string>('name', { required: true })
const hand = defineModel<HandSaid>('hand', { required: true })
const { t } = useI18n()
</script>

<template>
  <div class="player">
    <label class="field">{{ label }}<input v-model="name" maxlength="40" /></label>
    <select v-model="hand" :aria-label="t('tennis.padel.handOf', { name: name.trim() || label })">
      <option value="">{{ t('tennis.padel.handUnsaid') }}</option>
      <option value="right">{{ t('tennis.setup.right') }}</option>
      <option value="left">{{ t('tennis.setup.left') }}</option>
    </select>
  </div>
</template>

<style scoped>
.player {
  display: grid;
  gap: 4px;
  min-width: 0;
}
.player select {
  width: 100%;
  min-width: 0;
}
</style>
