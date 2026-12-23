<script setup lang="ts">
// The video with its overlay (what it shows, a preview, drawing it again), what was said of the match said again, and
// the files to take away: the video and match.json (schema/table_tennis.match.schema.json).
import { onUnmounted, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import MatchFields from '../components/MatchFields.vue'
import { api, DEFAULT_HUD, type HudOptions, type Job, type Match, type Settings } from '../lib/api'
import { toForm, toSaidAgain } from '../lib/form'

const props = defineProps<{ id: string; job: Job; match: Match }>()
const emit = defineEmits<{ correct: [changes: Partial<Settings>]; redraw: [] }>()
const { t } = useI18n()
const kept = props.match.settings.hud || {}
const hud = reactive<HudOptions>({
  ...DEFAULT_HUD,
  ...kept,
  colors: [...(kept.colors ?? DEFAULT_HUD.colors)] as [string, string],
})
const form = ref(toForm(props.match.settings))
const preview = ref('')
const at = props.match.points[0]?.hits[1]?.t ?? props.match.points[0]?.t0 ?? 1
const busy = ref(false)
const SHOWN = ['scoreboard', 'trail', 'bounces', 'shots', 'summary'] as const

async function look() {
  busy.value = true
  try {
    if (preview.value) URL.revokeObjectURL(preview.value)
    preview.value = await api.hudPreview(props.id, hud, at + 0.2)
  } catch (e) {
    alert((e as Error).message)
  } finally {
    busy.value = false
  }
}
onUnmounted(() => preview.value && URL.revokeObjectURL(preview.value))
const save = () =>
  emit('correct', { ...toSaidAgain(form.value, props.match.settings), hud: { ...hud, colors: [...hud.colors] } })
</script>

<template>
  <div class="two">
    <section class="panel">
      <h2>{{ t('tt.export.video') }}</h2>
      <div class="two">
        <label class="field">
          {{ t('tt.export.lang') }}
          <select v-model="hud.lang">
            <option value="fr">Français</option>
            <option value="en">English</option>
          </select>
        </label>
        <label class="field">
          {{ t('tt.export.corner') }}
          <select v-model="hud.corner">
            <option v-for="c in ['TL', 'TR', 'BL', 'BR'] as const" :key="c" :value="c">
              {{ t(`tt.export.corners.${c}`) }}
            </option>
          </select>
        </label>
        <label class="field">{{ t('tt.export.colorA') }}<input v-model="hud.colors[0]" type="color" /></label>
        <label class="field">{{ t('tt.export.colorB') }}<input v-model="hud.colors[1]" type="color" /></label>
      </div>
      <div class="row">
        <label v-for="k in SHOWN" :key="k" class="check">
          <input v-model="hud[k]" type="checkbox" /> {{ t(`tt.export.${k}`) }}
        </label>
      </div>
      <div class="row">
        <button class="btn" :disabled="busy" @click="look">{{ t('tt.export.preview') }}</button>
        <button class="btn primary" @click="save">{{ t('tt.export.save') }}</button>
        <button class="btn" @click="emit('redraw')">{{ t('tt.export.redraw') }}</button>
      </div>
      <small>{{ t('tt.export.help') }}</small>
      <img v-if="preview" :src="preview" alt="" class="preview" />
    </section>
    <div class="stack big">
      <section class="panel">
        <MatchFields v-model="form" />
        <button class="btn primary" @click="save">{{ t('tt.export.save') }}</button>
      </section>
      <section class="panel">
        <h2>{{ t('tt.export.files') }}</h2>
        <div class="row">
          <a v-if="job.has_output" class="btn" :href="api.downloadUrl(id)">{{ t('tt.export.downloadVideo') }}</a>
          <a class="btn" :href="api.matchUrl(id)">{{ t('tt.export.downloadMatch') }}</a>
        </div>
        <small>{{ t('tt.export.matchHelp') }}</small>
        <small>{{ t('tt.export.timings', { a: match.timings.analyse_s, r: match.timings.render_s ?? '–' }) }}</small>
      </section>
    </div>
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
