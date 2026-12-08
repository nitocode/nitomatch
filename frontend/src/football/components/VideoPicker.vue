<script setup lang="ts">
// Another video for a camera, or a new camera: one of the PC's videos (the data folder, or a folder given to the
// server) or one sent from this browser (phone included). Its cut comes after.
import { onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type Camera, type VideoFile } from '../lib/api'

/**
 * camera: a camera of the match, or null for a new camera. locate: the camera's own video is to be found on this
 * computer (a match brought from another one): its results stay, only the video's place changes.
 */
const props = defineProps<{ match: string; camera: Camera | null; locate?: boolean }>()
const emit = defineEmits<{ chosen: [camera: string]; close: [] }>()
const { t } = useI18n()
const videos = ref<VideoFile[]>([])
const chosen = ref('')
const sending = ref<{ name: string; progress: number } | null>(null)
const error = ref('')
const busy = ref(false)
const fileName = (props.camera?.file || '').split(/[\\/]/).pop() || ''

onMounted(async () => {
  try {
    videos.value = await api.videos()
    // the video to find: the one of the same name, when this computer has it
    if (props.locate)
      chosen.value = videos.value.find((v) => v.name.toLowerCase() === fileName.toLowerCase())?.path || ''
  } catch (e) {
    error.value = (e as Error).message
  }
})

async function send(e: Event) {
  const file = (e.target as HTMLInputElement).files?.[0]
  if (!file) return
  error.value = ''
  sending.value = { name: file.name, progress: 0 }
  try {
    const done = await api.upload(file, (p) => {
      if (sending.value) sending.value.progress = p
    })
    videos.value = await api.videos()
    chosen.value = done.path
  } catch (err) {
    error.value = (err as Error).message
  } finally {
    sending.value = null
  }
}

async function use() {
  if (!chosen.value) return
  busy.value = true
  error.value = ''
  try {
    const { camera } =
      props.locate && props.camera
        ? await api.locateVideo(props.match, props.camera.id, chosen.value)
        : await api.replaceVideo(props.match, props.camera?.id || '', chosen.value)
    emit('chosen', camera)
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack">
        <h2>
          {{
            camera
              ? t(locate ? 'football.picker.locate' : 'football.picker.other', { camera: camera.id })
              : t('football.picker.add')
          }}
        </h2>
        <small>{{ t(locate ? 'football.picker.locateHelp' : 'football.picker.help', { file: fileName }) }}</small>
      </div>
      <button class="btn ghost sm" @click="emit('close')">{{ t('football.close') }}</button>
    </header>
    <label class="field">
      {{ t('football.picker.fromPc') }}
      <select v-model="chosen">
        <option value="">{{ t('football.choose') }}</option>
        <option v-for="v in videos" :key="v.path" :value="v.path">
          {{ v.folder }} / {{ v.name }} ({{ t('football.megabytes', { n: v.size_mb }) }})
        </option>
      </select>
    </label>
    <label class="field">
      {{ t('football.picker.send') }}
      <input type="file" accept="video/*" :disabled="!!sending" @change="send" />
    </label>
    <div v-if="sending" class="stack">
      <small>{{ t('football.picker.sending', { name: sending.name, pct: Math.round(sending.progress * 100) }) }}</small>
      <div class="progress thin"><div :style="{ width: sending.progress * 100 + '%' }"></div></div>
    </div>
    <p v-if="camera?.detected && !locate" class="notice">{{ t('football.picker.aside', { camera: camera.id }) }}</p>
    <p v-if="error" class="error-box">{{ error }}</p>
    <div class="row">
      <button class="btn primary" :disabled="!chosen || busy || !!sending" @click="use">
        {{ t('football.picker.use') }}
      </button>
    </div>
  </section>
</template>
