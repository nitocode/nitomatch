<script setup lang="ts">
// What to keep of a camera's video: its original plays here; "start here" / "end here" at the moments wanted (an
// advert or the warm-up left out). The server makes the cut copy; the original is never touched.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Camera } from '../lib/api'
import { clock } from '../lib/format'

const props = defineProps<{ camera: Camera; busy?: boolean }>()
const emit = defineEmits<{ cut: [part: { camera: string; start: number; end: number | null }]; close: [] }>()
const { t } = useI18n()
const video = ref<HTMLVideoElement | null>(null)
const start = ref(props.camera.cut?.[0] ?? 0)
/** null = to the end */
const end = ref<number | null>(props.camera.cut?.[1] ?? null)
const length = ref(props.camera.source_s || 0)
const error = ref('')

/** "1:05", "65" or "01:05" -> 65 */
function parse(text: string): number | null {
  const parts = String(text).trim().split(':').map(Number)
  if (!parts.length || parts.some((v) => Number.isNaN(v))) return null
  return parts.reduce((s, v) => s * 60 + v, 0)
}
const here = () => Math.round((video.value?.currentTime || 0) * 10) / 10
function setStart(v: number) {
  start.value = Math.max(0, v)
}
function setEnd(v: number) {
  end.value = v >= length.value - 0.5 ? null : v
}
function typed(which: 'start' | 'end', e: Event) {
  const v = parse((e.target as HTMLInputElement).value)
  if (v == null) {
    error.value = t('football.cut.badTime')
    return
  }
  error.value = ''
  if (which === 'start') setStart(v)
  else setEnd(v)
}
function go(s: number) {
  if (video.value) video.value.currentTime = s
}
const kept = computed(() => (end.value ?? length.value) - start.value)
const valid = computed(() => kept.value >= 10)
const endText = computed(() => (end.value == null ? t('football.cut.theEnd') : clock(end.value)))
function cut() {
  if (!valid.value) {
    error.value = t('football.cut.tooShort')
    return
  }
  emit('cut', { camera: props.camera.id, start: start.value, end: end.value })
}
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack">
        <h2>{{ t('football.cut.title', { camera: camera.id }) }}</h2>
        <small>{{ t('football.cut.help') }}</small>
      </div>
      <button class="btn ghost sm" @click="emit('close')">{{ t('football.close') }}</button>
    </header>
    <video
      ref="video"
      :src="camera.source_url"
      controls
      playsinline
      preload="metadata"
      class="source"
      @loadedmetadata="length = video?.duration || length"
    ></video>
    <div class="cuts">
      <div class="stack">
        <label class="field">
          {{ t('football.cut.start') }}
          <input type="text" :value="clock(start)" inputmode="numeric" @change="typed('start', $event)" />
        </label>
        <div class="row">
          <button class="btn sm" @click="setStart(here())">{{ t('football.cut.startHere') }}</button>
          <button class="btn ghost sm" @click="go(start)">{{ t('football.cut.see') }}</button>
        </div>
      </div>
      <div class="stack">
        <label class="field">
          {{ t('football.cut.end') }}
          <input type="text" :value="endText" inputmode="numeric" @change="typed('end', $event)" />
        </label>
        <div class="row">
          <button class="btn sm" @click="setEnd(here())">{{ t('football.cut.endHere') }}</button>
          <button class="btn ghost sm" @click="setEnd(length)">{{ t('football.cut.toTheEnd') }}</button>
          <button v-if="end != null" class="btn ghost sm" @click="go(Math.max(0, (end ?? 0) - 3))">
            {{ t('football.cut.see') }}
          </button>
        </div>
      </div>
    </div>
    <p class="muted">
      {{
        t('football.cut.kept', {
          from: clock(start),
          to: endText,
          kept: clock(Math.max(0, kept)),
          total: clock(length),
        })
      }}
    </p>
    <p v-if="camera.detected" class="notice warn">{{ t('football.cut.redo') }}</p>
    <p v-if="error" class="error-box">{{ error }}</p>
    <div class="row">
      <button class="btn primary" :disabled="busy || !valid" @click="cut">{{ t('football.cut.do') }}</button>
    </div>
  </section>
</template>

<style scoped>
.source {
  width: 100%;
  max-height: 52vh;
  background: #000;
  border-radius: var(--radius);
}
.cuts {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));
}
</style>
