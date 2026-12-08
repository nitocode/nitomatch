<script setup lang="ts">
// How long each step takes on this PC (timings.jsonl, written after every job), and what a whole match would take.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type Step, type Timings } from '../lib/api'
import { downloadJson } from '../../lib/exporting'
import { duration, num } from '../lib/format'

const props = defineProps<{ match: string; refresh?: number }>()
const { t, locale } = useI18n()
const report = ref<Timings | null>(null)
const error = ref('')
const minutes = ref(60)
const open = ref('')

async function load() {
  try {
    report.value = await api.timings(props.match)
  } catch (e) {
    error.value = (e as Error).message
  }
}
watch(() => props.refresh, load, { immediate: true })

/** the kinds of step, in the order of the analysis; their name: `football.kind.<kind>` */
const KINDS = [
  'sync',
  'detect',
  'drift',
  'teams',
  'identify',
  'scoreboard',
  'fuse',
  'events',
  'stats',
  'minimap',
  'cut',
]
const PER_CAMERA = ['detect', 'drift', 'teams', 'identify']
const kindName = (k: string) => (KINDS.includes(k) ? t(`football.kind.${k}`) : k)
const jobName = (k: string) =>
  ['analyse', 'names', 'answers', 'minimap', 'cut', 'calibrate'].includes(k) ? t(`football.job.${k}`) : k
const stateName = (s: string) =>
  ['done', 'failed', 'cancelled', 'waiting', 'running'].includes(s) ? t(`football.state.${s}`) : s
const stepName = (s: Step) => (s.kind ? kindName(s.kind) + (s.camera ? ` (${s.camera})` : '') : s.label)

const rates = computed(() => report.value?.rates || {})
const cameras = computed(() => report.value?.cameras || 1)
// seconds of computing for `minutes` of video, for the steps given
function total(kinds: string[]) {
  const known = kinds.filter((k) => rates.value[k])
  const s = known.reduce(
    (sum, k) => sum + rates.value[k].s_per_min * minutes.value * (PER_CAMERA.includes(k) ? cameras.value : 1),
    0,
  )
  return { s, missing: kinds.filter((k) => !rates.value[k]) }
}
const forecasts = computed(() => [
  {
    label: t('football.timing.full'),
    ...total(['detect', 'drift', 'teams', 'identify', 'scoreboard', 'fuse', 'events', 'stats']),
  },
  { label: t('football.timing.recompute'), ...total(['identify', 'fuse', 'events', 'stats']) },
  { label: t('football.timing.minimaps', { cameras: t('football.nCameras', cameras.value) }), ...total(['minimap']) },
])
const measured = computed(() => KINDS.filter((k) => rates.value[k]))
const machine = computed(() => {
  const m = Object.values(rates.value)[0]?.machine || report.value?.records?.[0]?.machine || {}
  return m.gpu
    ? `${m.gpu} (${t('football.timing.profile', { profile: m.profile })})`
    : m.profile
      ? t('football.timing.profile', { profile: m.profile })
      : ''
})
const when = (iso: string | null | undefined) =>
  iso
    ? new Date(iso).toLocaleString(locale.value === 'fr' ? 'fr-FR' : 'en-GB', {
        day: '2-digit',
        month: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      })
    : '–'
const perMinute = (s: Step) => (s.duration_s != null && s.video_s ? `${num((60 * s.duration_s) / s.video_s)} s` : '–')
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack">
        <h2>{{ t('football.timing.title') }}</h2>
        <small>{{ t('football.timing.measured') }}{{ machine ? `: ${machine}` : '' }}.</small>
      </div>
      <button v-if="report?.records.length" class="btn sm" @click="downloadJson(report, `timings-${match}.json`)">
        ⬇ JSON
      </button>
    </header>
    <p v-if="error" class="error-box">{{ error }}</p>
    <template v-if="report">
      <p v-if="!report.records.length" class="muted">{{ t('football.timing.nothing') }}</p>
      <template v-else>
        <div class="row">
          <span>{{ t('football.timing.forMatch') }}</span>
          <select v-model.number="minutes" class="pick" :aria-label="t('football.timing.length')">
            <option :value="30">30 min</option>
            <option :value="50">50 min</option>
            <option :value="60">1 h</option>
            <option :value="90">1 h 30</option>
          </select>
          <span>{{ t('football.timing.filmedBy', { cameras: t('football.nCameras', cameras) }) }}</span>
        </div>
        <div class="tiles">
          <div v-for="f in forecasts" :key="f.label" class="tile">
            <small>{{ f.label }}</small>
            <b>{{ f.s && !f.missing.length ? `≈ ${duration(f.s)}` : '–' }}</b>
            <small v-if="f.missing.length" class="muted">
              {{ t('football.timing.missing', { steps: f.missing.map((k) => kindName(k).toLowerCase()).join(', ') }) }}
            </small>
          </div>
        </div>
        <p v-if="!rates.detect" class="muted small">{{ t('football.timing.noDetect') }}</p>

        <h3>{{ t('football.timing.perStep') }}</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{{ t('football.timing.step') }}</th>
                <th class="num">{{ t('football.timing.perMinute') }}</th>
                <th>{{ t('football.timing.measuredOn') }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="k in measured" :key="k">
                <td>{{ kindName(k) }}</td>
                <td class="num">{{ num(rates[k].s_per_min) }} s</td>
                <td>{{ when(rates[k].measured) }}{{ rates[k].long ? '' : ` ${t('football.timing.shortClip')}` }}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h3>{{ t('football.timing.history') }}</h3>
        <div class="history">
          <div v-for="r in report.records" :key="r.id" class="entry">
            <button class="line" :aria-expanded="open === r.id" @click="open = open === r.id ? '' : r.id">
              <span>{{ when(r.started) }}</span>
              <span class="what">{{ jobName(r.kind) }}</span>
              <span class="badge" :class="r.state === 'done' ? 'done' : 'uploaded'">{{ stateName(r.state) }}</span>
              <b class="time">{{ duration(r.duration_s) }}</b>
            </button>
            <div v-if="open === r.id" class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{{ t('football.timing.step') }}</th>
                    <th class="num">{{ t('football.timing.took') }}</th>
                    <th class="num">{{ t('football.timing.video') }}</th>
                    <th class="num">{{ t('football.timing.perMinuteShort') }}</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="(s, k) in r.steps" :key="k">
                    <td>
                      {{ stepName(s) }}<span v-if="s.state !== 'done'" class="muted"> · {{ stateName(s.state) }}</span>
                    </td>
                    <td class="num">{{ duration(s.duration_s) }}</td>
                    <td class="num">{{ s.video_s ? duration(s.video_s) : '–' }}</td>
                    <td class="num">{{ s.state === 'done' ? perMinute(s) : '–' }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </template>
    </template>
  </section>
</template>

<style scoped>
.tiles {
  display: grid;
  gap: 10px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr));
}
.tile {
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 10px 12px;
  display: grid;
  gap: 4px;
}
.tile b {
  font-size: 22px;
  font-variant-numeric: tabular-nums;
  color: var(--accent);
}
.pick {
  width: auto;
}
.history {
  display: grid;
  gap: 4px;
}
.entry {
  border-bottom: 1px solid var(--line);
  padding-bottom: 4px;
}
.line {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 10px;
  font: inherit;
  font-weight: 500;
  color: var(--text);
  background: transparent;
  border: 0;
  padding: 6px 4px;
  min-height: 36px;
  cursor: pointer;
}
.line .what {
  flex: 1;
  text-align: left;
  overflow: hidden;
  text-overflow: ellipsis;
}
.line .time {
  font-variant-numeric: tabular-nums;
}
</style>
