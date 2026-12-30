<script setup lang="ts">
// The HUD of the video, chosen on the points of the match, and the video drawn again with it; what was said of the
// match said again; the files to take away: the video and match.json (schema/table_tennis.match.schema.json).
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import HudDesigner from '../components/HudDesigner.vue'
import HudPreview from '../components/HudPreview.vue'
import MatchFields from '../components/MatchFields.vue'
import CondensedMatch from '../components/CondensedMatch.vue'
import { api, hudStore, type Job, type Match, type Settings } from '../lib/api'
import { toForm, toSaidAgain } from '../lib/form'
import { withDefaults, type HudOptions, type Scene } from '../lib/hud'

const props = defineProps<{ id: string; job: Job; match: Match; busy: boolean }>()
const emit = defineEmits<{
  correct: [changes: Partial<Settings>]
  redraw: [hud: HudOptions]
  condensed: []
  cancel: []
}>()
const { t } = useI18n()
const hud = ref(withDefaults(props.match.settings.hud))
const form = ref(toForm(props.match.settings))
const scene = ref<Scene>('rally')

/** the point the preview shows: one with a few strokes, and the last of them that says the most */
const point = [...props.match.points].sort((a, b) => Math.min(b.strokes, 6) - Math.min(a.strokes, 6))[0]
const shown = point?.hits.filter((h) => h.speed_kmh && h.spin).at(-1) ?? point?.hits.at(-1)
const moment = (s: Scene) => (s === 'point' ? (point?.t1 ?? 0) + 1.2 : (shown?.t ?? point?.t0 ?? 1) + 0.15)
const draw = (look: HudOptions, s: Scene, signal: AbortSignal) => api.hudPreview(props.id, look, moment(s), signal)
</script>

<template>
  <div class="stack big">
    <CondensedMatch
      :id="id"
      :job="job"
      :match="match"
      :busy="busy"
      @make="emit('condensed')"
      @cancel="emit('cancel')"
    />
    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('tt.hud.title') }}</h2>
          <small>{{ t('tt.hud.intro') }}</small>
        </div>
      </header>
      <div class="studio">
        <HudPreview
          v-model:scene="scene"
          :hud="hud"
          :draw="draw"
          :width="match.video.width"
          :height="match.video.height"
          :note="t('tt.hud.matchNote')"
        />
        <div class="stack big">
          <HudDesigner v-model="hud" v-model:scene="scene" :names="match.names" :store="hudStore" />
          <button class="btn primary" :disabled="busy" @click="emit('redraw', hud)">{{ t('tt.export.redraw') }}</button>
          <small>{{ t('tt.export.redrawHelp') }}</small>
        </div>
      </div>
    </section>
    <div class="two">
      <section class="panel">
        <h2>{{ t('tt.export.match') }}</h2>
        <MatchFields v-model="form" />
        <button class="btn primary" :disabled="busy" @click="emit('correct', toSaidAgain(form, match.settings))">
          {{ t('tt.export.save') }}
        </button>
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
