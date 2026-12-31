<script setup lang="ts">
// The HUD video (what it shows, a preview, drawing it again), the names and the score corrected, and the files to
// take away: the video and match.json (schema/tennis.match.schema.json).
import { onUnmounted, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { racketApi, DEFAULT_HUD, type HudOptions, type Job, type Match, type Settings } from '../lib/api'
import { usePadel } from '../lib/sport'
import PadelVideo from '../components/PadelVideo.vue'
const padel = usePadel()
const api = racketApi(padel)

const props = defineProps<{ id: string; job: Job; match: Match; version: number }>()
const emit = defineEmits<{ correct: [changes: Partial<Settings>]; redraw: [] }>()
const { t } = useI18n()
const hud = reactive<HudOptions>({ ...DEFAULT_HUD, ...(props.match.settings.hud || {}) })
const names = reactive<[string, string]>([props.match.settings.names?.[0] || '', props.match.settings.names?.[1] || ''])
const preview = ref('')
const previewAt = ref(props.match.points[0]?.t0 ?? 1)
const busy = ref(false)

async function look() {
  busy.value = true
  try {
    if (preview.value) URL.revokeObjectURL(preview.value)
    preview.value = await api.hudPreview(props.id, hud, previewAt.value)
  } catch (e) {
    alert((e as Error).message)
  } finally {
    busy.value = false
  }
}
onUnmounted(() => preview.value && URL.revokeObjectURL(preview.value))
function save() {
  emit('correct', { hud: { ...hud }, names: [names[0].trim(), names[1].trim()] })
}
</script>

<template>
  <div :class="padel ? 'stack big' : 'two'">
    <PadelVideo v-if="padel" :id="id" :match="match" @correct="emit('correct', $event)" @redraw="emit('redraw')" />
    <section v-else class="panel">
      <h2>{{ t('tennis.export.video') }}</h2>
      <div class="two">
        <label class="field">{{ t('tennis.setup.nameA') }}<input v-model="names[0]" maxlength="40" /></label>
        <label class="field">{{ t('tennis.setup.nameB') }}<input v-model="names[1]" maxlength="40" /></label>
      </div>
      <div class="two">
        <label class="field">
          {{ t('tennis.export.lang') }}
          <select v-model="hud.lang">
            <option value="fr">Français</option>
            <option value="en">English</option>
          </select>
        </label>
        <label class="field">
          {{ t('tennis.export.corner') }}
          <select v-model="hud.corner">
            <option v-for="c in ['TL', 'TR', 'BL', 'BR']" :key="c" :value="c">
              {{ t(`tennis.export.corners.${c}`) }}
            </option>
          </select>
        </label>
        <label class="field">{{ t('tennis.export.accent') }}<input v-model="hud.accent" type="color" /></label>
      </div>
      <div class="row">
        <label class="check"
          ><input v-model="hud.scoreboard" type="checkbox" /> {{ t('tennis.export.scoreboard') }}</label
        >
        <label class="check"><input v-model="hud.trail" type="checkbox" /> {{ t('tennis.export.trail') }}</label>
        <label class="check"><input v-model="hud.bounces" type="checkbox" /> {{ t('tennis.export.bounces') }}</label>
        <label class="check"><input v-model="hud.shots" type="checkbox" /> {{ t('tennis.export.shots') }}</label>
      </div>
      <div class="row">
        <button class="btn" :disabled="busy" @click="look">{{ t('tennis.export.preview') }}</button>
        <button class="btn primary" @click="save">{{ t('tennis.export.save') }}</button>
        <button class="btn" @click="emit('redraw')">{{ t('tennis.export.redraw') }}</button>
      </div>
      <small>{{ t('tennis.export.help') }}</small>
      <img v-if="preview" :src="preview" alt="" class="preview" />
    </section>
    <section class="panel">
      <h2>{{ t('tennis.export.files') }}</h2>
      <div class="stack">
        <a v-if="job.has_output" class="btn" :href="api.downloadUrl(id)">{{ t('tennis.export.downloadVideo') }}</a>
        <a class="btn" :href="api.matchUrl(id)">{{ t('tennis.export.downloadMatch') }}</a>
      </div>
      <small>{{ t('tennis.export.matchHelp') }}</small>
      <small>{{ t('tennis.export.timings', { a: match.timings.analyse_s, r: match.timings.render_s ?? '–' }) }}</small>
    </section>
  </div>
</template>

<style scoped>
.check {
  display: flex;
  gap: 6px;
  align-items: center;
}
.preview {
  width: 100%;
  border-radius: var(--radius);
}
</style>
