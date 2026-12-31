<script setup lang="ts">
// The HUD of an analysed padel video, chosen on the match itself with table tennis's designer, and the four players: names and racket hands.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import HudDesigner from '../../table-tennis/components/HudDesigner.vue'
import HudPreview from '../../table-tennis/components/HudPreview.vue'
import { withDefaults, type HudOptions, type Scene } from '../../table-tennis/lib/hud'
import '../../table-tennis/table-tennis.css'
import { padelApi, padelHudStore, type Match, type Settings } from '../lib/api'
import { fromFour, toFour, toHands } from '../lib/four'
import { PADEL_HUD } from '../lib/hud'
import FourNames from './FourNames.vue'

const props = defineProps<{ id: string; match: Match }>()
const emit = defineEmits<{ correct: [changes: Partial<Settings>]; redraw: [] }>()
const { t } = useI18n()
const hud = ref(withDefaults(props.match.settings.hud, 'fr', PADEL_HUD.defaults))
const four = ref(
  toFour(props.match.settings.players?.length ? props.match.settings.players : null, props.match.settings.names),
)
const hands = ref(toHands(props.match.settings))
const scene = ref<Scene>('rally')

/** the point the preview shows: one with a few strokes, at the last of them whose speed is known */
const strokes = (p?: Match['points'][number]) => p?.rallies.at(-1)?.hits ?? []
const point = [...props.match.points].sort((a, b) => Math.min(strokes(b).length, 6) - Math.min(strokes(a).length, 6))[0]
const shown =
  strokes(point)
    .filter((h) => h.flight?.ok)
    .at(-1) ?? strokes(point).at(-1)
const moment = (s: Scene) => (s === 'point' ? (point?.t1 ?? 0) + 1.2 : (shown?.t ?? point?.t0 ?? 1) + 0.15)
const draw = (look: HudOptions, s: Scene, signal: AbortSignal) => padelApi.hudPreview(props.id, look, moment(s), signal)
</script>

<template>
  <div class="tt">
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
          <HudDesigner
            v-model="hud"
            v-model:scene="scene"
            :names="match.names"
            :store="padelHudStore"
            :kit="PADEL_HUD"
          />
          <FourNames v-model="four" v-model:hands="hands" />
          <div class="row">
            <button
              class="btn primary"
              @click="emit('correct', { hud, ...fromFour(four), player_hands: hands, hands: {} })"
            >
              {{ t('tennis.export.save') }}
            </button>
            <button class="btn" @click="emit('redraw')">{{ t('tennis.export.redraw') }}</button>
          </div>
          <small>{{ t('tennis.export.help') }}</small>
        </div>
      </div>
    </section>
  </div>
</template>
