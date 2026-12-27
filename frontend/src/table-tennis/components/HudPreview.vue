<script setup lang="ts">
// The HUD as the video will have it: a picture drawn by the engine, again after each change. `draw` asks for it: on a
// made-up rally before the analysis, on the match itself after.
import { onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { HudOptions, Scene } from '../lib/hud'

const props = defineProps<{
  hud: HudOptions
  /** what the picture depends on besides the HUD (the moment, the names) */
  about?: unknown
  draw: (hud: HudOptions, scene: Scene, signal: AbortSignal) => Promise<Blob>
  width: number
  height: number
  note: string
}>()
const scene = defineModel<Scene>('scene', { default: 'rally' })
const { t } = useI18n()

const src = ref('')
const loading = ref(false)
const error = ref('')
let timer: number | undefined
let asked: AbortController | null = null

async function refresh() {
  asked?.abort()
  const mine = new AbortController()
  asked = mine
  loading.value = true
  try {
    const url = URL.createObjectURL(await props.draw(props.hud, scene.value, mine.signal))
    if (mine.signal.aborted) return URL.revokeObjectURL(url)
    if (src.value) URL.revokeObjectURL(src.value)
    src.value = url
    error.value = ''
  } catch (e) {
    if (!mine.signal.aborted) error.value = (e as Error).message
  } finally {
    if (asked === mine) loading.value = false
  }
}
watch(
  () => JSON.stringify([props.hud, scene.value, props.about]),
  () => {
    clearTimeout(timer)
    // a moment after the last change: a slider dragged asks for one picture, not twenty
    timer = window.setTimeout(refresh, 200)
  },
  { immediate: true },
)
onBeforeUnmount(() => {
  clearTimeout(timer)
  asked?.abort()
  if (src.value) URL.revokeObjectURL(src.value)
})
</script>

<template>
  <div class="hud-preview">
    <div class="frame" :style="{ aspectRatio: `${width} / ${height}` }" :aria-busy="loading">
      <img v-if="src" :src="src" :alt="t('tt.hud.previewAlt')" />
      <span v-else-if="loading" class="wait"><i class="spinner" />{{ t('tt.hud.previewFirst') }}</span>
      <i v-if="src && loading" class="spinner busy" />
    </div>
    <p v-if="error" class="error-box" role="alert">{{ t('tt.hud.previewFailed', { why: error }) }}</p>
    <div class="bar">
      <div class="seg sm" role="group" :aria-label="t('tt.hud.scene')">
        <button
          v-for="s in ['rally', 'point'] as const"
          :key="s"
          type="button"
          :class="{ on: scene === s }"
          :aria-pressed="scene === s"
          @click="scene = s"
        >
          {{ t(`tt.hud.scenes.${s}`) }}
        </button>
      </div>
      <small>{{ note }}</small>
    </div>
  </div>
</template>

<style scoped>
.hud-preview {
  display: grid;
  gap: 10px;
  min-width: 0;
}
.frame {
  position: relative;
  width: 100%;
  max-height: 72vh;
  background: #000;
  border-radius: var(--radius);
  overflow: hidden;
}
.frame img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.wait {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  color: var(--muted);
  font-size: 13px;
}
.spinner {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: 3px solid rgba(79, 216, 255, 0.25);
  border-top-color: var(--accent);
  animation: turn 0.8s linear infinite;
}
.spinner.busy {
  position: absolute;
  right: 12px;
  bottom: 12px;
  width: 18px;
  height: 18px;
  border-width: 2px;
}
@keyframes turn {
  to {
    transform: rotate(360deg);
  }
}
.bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 14px;
}
</style>
