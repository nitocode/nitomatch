<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, NO_ANSWER, type Storage } from '../lib/api'

const { t, te, n } = useI18n()
const storage = ref<Storage | null>(null)
const folder = ref('')
const busy = ref(false)
const error = ref('')

const waiting = computed(() => !!storage.value && storage.value.next !== storage.value.folder)
const free = (bytes: number | null) =>
  bytes === null ? '' : t('storage.free', { size: n(Math.floor(bytes / 1024 ** 3)) })

/** The server answers a code, told in the language of the interface; anything else is shown as it is. */
function told(e: unknown): string {
  const msg = (e as Error).message
  if (msg === NO_ANSWER || e instanceof TypeError) return t('app.offlineHint')
  return te(`storage.errors.${msg}`) ? t(`storage.errors.${msg}`) : msg
}

async function ask(request: () => Promise<Storage>) {
  busy.value = true
  error.value = ''
  try {
    storage.value = await request()
    folder.value = ''
  } catch (e) {
    error.value = told(e)
  } finally {
    busy.value = false
  }
}

onMounted(() => ask(api.storage))
</script>

<template>
  <main class="container storage-page">
    <h1>{{ t('storage.title') }}</h1>
    <p class="muted">{{ t('storage.lead') }}</p>

    <section v-if="storage" class="panel">
      <div class="muted small">{{ t('storage.current') }}</div>
      <div class="path">{{ storage.folder }}</div>
      <div class="muted small">{{ free(storage.free_bytes) }}</div>

      <div v-if="waiting" class="next" role="status">
        <div class="muted small">{{ t('storage.next') }}</div>
        <div class="path">{{ storage.next }}</div>
        <div class="muted small">{{ free(storage.next_free_bytes) }}</div>
        <p>{{ t('storage.saved') }}</p>
      </div>

      <p v-if="storage.locked" class="muted">{{ t('storage.locked') }}</p>
      <form v-else @submit.prevent="ask(() => api.chooseStorage(folder))">
        <label for="storage-folder">{{ t('storage.label') }}</label>
        <input
          id="storage-folder"
          v-model="folder"
          type="text"
          spellcheck="false"
          autocomplete="off"
          :placeholder="t('storage.placeholder')"
        />
        <div class="muted small">{{ t('storage.hint') }}</div>
        <div class="buttons">
          <button class="btn primary" :disabled="busy || !folder.trim()">{{ t('storage.save') }}</button>
          <button
            v-if="storage.next !== storage.default"
            type="button"
            class="btn ghost"
            :disabled="busy"
            @click="ask(() => api.chooseStorage(null))"
          >
            {{ t('storage.reset') }}
          </button>
        </div>
      </form>
    </section>
    <div v-if="error" class="error-box" role="alert">{{ error }}</div>

    <section v-if="storage && !storage.locked">
      <h2>{{ t('storage.moveTitle') }}</h2>
      <p class="muted">{{ t('storage.move') }}</p>
      <p class="muted">{{ t('storage.moveCopy') }}</p>
    </section>
  </main>
</template>

<style scoped>
.storage-page {
  max-width: 760px;
}
.path {
  font-weight: 600;
  overflow-wrap: anywhere;
  margin: 2px 0;
}
.next {
  margin-top: 16px;
  padding-left: 12px;
  border-left: 3px solid var(--accent);
}
.next p {
  margin: 8px 0 0;
}
form {
  display: grid;
  gap: 8px;
  margin-top: 20px;
}
label {
  font-weight: 600;
}
.buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 6px;
}
.error-box {
  margin-top: 14px;
}
h2 {
  margin: 28px 0 8px;
  font-size: 20px;
}
</style>
