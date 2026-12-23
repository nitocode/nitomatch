<script setup lang="ts">
// Preparing a table tennis analysis: the part of the video to analyse, the table's four corners on a picture (put on
// its edges by the server, which also says which end is which), who plays, the format and the score at the start.
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import '../table-tennis.css'
import MatchFields from '../components/MatchFields.vue'
import TableCorners from '../components/TableCorners.vue'
import { api, clock, DEFAULT_HUD, type Job, type Point } from '../lib/api'
import { toForm, toSaid } from '../lib/form'

const { t, locale } = useI18n()
const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const job = ref<Job | null>(null)
const error = ref('')
const busy = ref(false)
const time = ref(1)
const corners = ref<Point[]>([])
/** the server put them in its order: the table can be drawn over the picture, its ends named */
const ordered = ref(false)
/** the picture they were placed on: a camera that moves is followed from it */
const cornersT = ref<number | null>(null)
const snapping = ref(false)
const snapNote = ref('')
const form = ref(toForm(null))
const trim = reactive({ on: false, start: 0, end: 0 })
const duration = computed(() => job.value?.meta?.duration_s || 0)
const frameUrl = computed(() => (job.value ? api.frameUrl(id.value, time.value) : ''))

onMounted(async () => {
  try {
    job.value = await api.job(id.value)
    trim.end = duration.value
    time.value = Math.min(5, duration.value / 2)
    const s = job.value.settings || job.value.cancelled_settings
    if (!s) return
    corners.value = s.corners
    cornersT.value = s.corners_t ?? null
    if (cornersT.value !== null) time.value = cornersT.value
    form.value = toForm(s)
    if (s.trim) Object.assign(trim, { on: true, start: s.trim[0], end: s.trim[1] })
    void snap(true)
  } catch (e) {
    error.value = (e as Error).message
  }
})
watch(
  () => trim.on,
  (on) => {
    if (on && trim.end <= trim.start) trim.end = duration.value
  },
)

function moved() {
  cornersT.value = time.value
  snapNote.value = ''
}
function clear() {
  corners.value = []
  ordered.value = false
  snapNote.value = ''
}
/** the corners on the edges of the table, in the engine's order; `quiet`: only the order (corners placed before) */
async function snap(quiet = false) {
  if (corners.value.length !== 4) return
  snapping.value = true
  try {
    const got = await api.snap(id.value, corners.value, time.value)
    corners.value = got.corners
    ordered.value = true
    if (!quiet) {
      cornersT.value = time.value
      snapNote.value =
        got.how === 'lines' ? t('tt.setup.snapLines', { px: got.error_px?.toFixed(1) }) : t('tt.setup.snapRough')
    }
  } catch (e) {
    snapNote.value = (e as Error).message
  } finally {
    snapping.value = false
  }
}
const middle = (a: Point, b: Point): Point => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
const ends = computed(() => {
  const c = corners.value
  if (c.length !== 4) return []
  const at = form.value.end === '' ? null : form.value.end === 'A' ? 0 : 1
  return [middle(c[0], c[1]), middle(c[2], c[3])].map((p, k) => {
    const side = at === null ? null : k === 0 ? at : 1 - at
    const name = side === null ? '' : form.value.names[side] || ['A', 'B'][side]
    return { at: p, side, name: [t('tt.setup.side', { n: k + 1 }), name].filter(Boolean).join(' · ') }
  })
})

const ready = computed(() => corners.value.length === 4 && !busy.value && !snapping.value)
async function start() {
  if (!job.value) return
  busy.value = true
  error.value = ''
  try {
    await api.start(id.value, {
      ...toSaid(form.value),
      corners: corners.value,
      corners_t: cornersT.value,
      trim: trim.on ? [trim.start, trim.end] : null,
      point_overrides: {},
      hud: { ...DEFAULT_HUD, ...(job.value.settings?.hud || {}), lang: locale.value === 'en' ? 'en' : 'fr' },
    })
    router.push({ name: 'table-tennis-job', params: { id: id.value } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="container tt wide">
    <RouterLink :to="{ name: 'table-tennis-home' }" class="muted small">← {{ t('tt.back') }}</RouterLink>
    <h1>{{ t('tt.setup.title') }}</h1>
    <p v-if="error" class="error-box">{{ error }}</p>
    <div v-if="job" class="layout">
      <section class="panel">
        <header>
          <div class="stack tight">
            <h2>{{ t('tt.setup.table') }}</h2>
            <small role="status">{{
              corners.length < 4 ? t('tt.setup.click', { n: corners.length }) : t('tt.setup.drag')
            }}</small>
          </div>
          <div class="row">
            <button class="btn sm" :disabled="corners.length !== 4 || snapping" @click="snap()">
              {{ snapping ? t('tt.setup.snapping') : t('tt.setup.snap') }}
            </button>
            <button class="btn sm ghost" :disabled="!corners.length" @click="clear">{{ t('tt.setup.clear') }}</button>
          </div>
        </header>
        <TableCorners
          v-model="corners"
          :width="job.meta.width"
          :height="job.meta.height"
          :locked="snapping"
          :ordered="ordered"
          :ends="ends"
          @moved="moved"
          @placed="snap()"
        >
          <img :src="frameUrl" alt="" draggable="false" />
        </TableCorners>
        <small v-if="snapNote" role="status">{{ snapNote }}</small>
        <div class="row moment">
          <input v-model.number="time" type="range" min="0" :max="duration" step="0.1" />
          <span class="mono">{{ clock(time) }}</span>
        </div>
        <small>{{ t('tt.setup.cornersHelp') }}</small>
      </section>

      <section class="panel">
        <fieldset>
          <legend>{{ t('tt.setup.part') }}</legend>
          <label class="check"><input v-model="trim.on" type="checkbox" /> {{ t('tt.setup.trim') }}</label>
          <div v-if="trim.on" class="two">
            <label v-for="k in ['start', 'end'] as const" :key="k" class="field">
              {{ t(k === 'start' ? 'tt.setup.from' : 'tt.setup.to') }}
              <span class="row">
                <input v-model.number="trim[k]" type="number" min="0" :max="duration" step="0.1" />
                <button class="btn sm ghost" @click="trim[k] = time">{{ t('tt.setup.here') }}</button>
              </span>
            </label>
          </div>
        </fieldset>
        <MatchFields v-model="form" />
        <button class="btn primary" :disabled="!ready" @click="start">
          {{ busy ? t('tt.setup.starting') : t('tt.setup.start') }}
        </button>
        <small v-if="corners.length !== 4">{{ t('tt.setup.needCorners') }}</small>
      </section>
    </div>
  </main>
</template>

<style scoped>
.layout {
  display: grid;
  gap: 16px;
  grid-template-columns: minmax(0, 2fr) minmax(300px, 1fr);
  align-items: start;
}
@media (max-width: 980px) {
  .layout {
    grid-template-columns: 1fr;
  }
}
.moment input {
  flex: 1;
}
.mono {
  font-variant-numeric: tabular-nums;
}
.check {
  display: flex;
  gap: 8px;
  align-items: center;
}
</style>
