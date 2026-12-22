<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import { roomMessage, type NoRoom } from '../lib/room'

defineProps<{ room: NoRoom }>()
const { t } = useI18n()
</script>

<template>
  <div class="error-box" role="alert">
    <p>{{ roomMessage(room) }}</p>
    <RouterLink to="/storage" class="btn sm">{{ t('room.open') }}</RouterLink>
  </div>
</template>

<style scoped>
p {
  margin: 0 0 10px;
}
</style>
