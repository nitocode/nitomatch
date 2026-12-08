<script setup lang="ts">
// A match brought from another computer: the file made by its export (the Export tab of a match). When the match
// is already here, the page asks whether the file takes its place (what is here is put aside, not deleted) or
// comes next to it. The videos are not in the file: those this computer does not have are said.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, ImportConflict, type Imported } from '../lib/api'

const emit = defineEmits<{ imported: [id: string] }>()
const { t } = useI18n()
const input = ref<HTMLInputElement | null>(null)
const sending = ref<number | null>(null)
const error = ref('')
/** the file of a match that is already here: replace or copy? */
const conflict = ref<File | null>(null)
const done = ref<Imported | null>(null)

async function send(file: File, mode: 'new' | 'replace' | 'copy' = 'new') {
  error.value = ''
  conflict.value = null
  done.value = null
  sending.value = 0
  try {
    const result = await api.importBundle(file, mode, (share) => (sending.value = share))
    // every video is here: straight to the match; otherwise say which ones are missing first
    if (result.videos.every((v) => v.found)) emit('imported', result.id)
    else done.value = result
  } catch (e) {
    if (e instanceof ImportConflict) conflict.value = file
    else error.value = (e as Error).message
  } finally {
    sending.value = null
  }
}
function picked(event: Event) {
  const el = event.target as HTMLInputElement
  const file = el.files?.[0]
  el.value = ''
  if (file) send(file)
}
const missing = () =>
  (done.value?.videos || [])
    .filter((v) => !v.found)
    .map((v) => v.name)
    .join(', ')
</script>

<template>
  <button class="btn" :disabled="sending !== null" @click="input?.click()">
    {{
      sending === null ? t('football.import.button') : t('football.import.sending', { pct: Math.round(sending * 100) })
    }}
  </button>
  <input ref="input" type="file" accept=".zip,application/zip" hidden @change="picked" />
  <div v-if="error || conflict || done" class="report">
    <p v-if="error" class="error-box">{{ error }}</p>
    <div v-if="conflict" class="notice warn stack">
      <span>{{ t('football.import.exists') }}</span>
      <div class="row choices">
        <button class="btn sm primary" @click="send(conflict, 'replace')">{{ t('football.import.replace') }}</button>
        <button class="btn sm" @click="send(conflict, 'copy')">{{ t('football.import.copy') }}</button>
        <button class="btn sm ghost" @click="conflict = null">{{ t('football.import.cancel') }}</button>
      </div>
      <small>{{ t('football.import.replaceHelp') }}</small>
    </div>
    <div v-if="done" class="notice stack">
      <span
        >{{ t('football.import.done', { name: done.name }) }}
        {{ t('football.import.missing', { videos: missing() }) }}</span
      >
      <div class="row choices">
        <button class="btn sm primary" @click="emit('imported', done.id)">{{ t('football.import.open') }}</button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.report {
  flex: 1 1 100%;
  display: grid;
  gap: 8px;
  text-align: left;
  max-width: 640px;
}
.choices {
  justify-content: flex-start;
}
</style>
