<script setup lang="ts">
// Export: the match report made to measure. A template to start from (or the owner's own), the parts to show, the
// players, then the way out: a web page, a PDF, images, JSON or spreadsheet tables. The preview is the report.
// Above it: the whole match as one file, to carry it to another computer.
import { computed, onMounted, ref, watch, type Ref } from 'vue'
import { useI18n } from 'vue-i18n'
import ExchangePanel from '../components/ExchangePanel.vue'
import ReportPreview from '../components/ReportPreview.vue'
import { api, type PlayerStats, type ReportTemplate, type Results } from '../lib/api'
import { download, downloadJson } from '../../lib/exporting'
import { METRICS, derived, longDate, metricLabel } from '../lib/format'
import { shortLabels } from '../lib/pitch'
import {
  FORMATS,
  SECTIONS,
  TEMPLATES,
  printHtml,
  reportCsv,
  reportHtml,
  reportImages,
  reportJson,
  slug,
  templateLabel,
  type Template,
} from '../lib/report'

const props = defineProps<{ match: string }>()
const { t } = useI18n()
const data = ref<Results | null>(null)
const error = ref('')
/** the owner's templates */
const saved = ref<ReportTemplate[]>([])
const template = ref(TEMPLATES[0].name)
const sections = ref([...TEMPLATES[0].sections])
const metrics = ref([...TEMPLATES[0].metrics])
const format = ref(TEMPLATES[0].format)
/** 'all', a team id, or 'pick' */
const who = ref('all')
const picked = ref<string[]>([])
const title = ref('')
const subtitle = ref('')
const busy = ref(false)
const said = ref('')
const naming = ref(false)
const newName = ref('')
const preview = ref<{ root: HTMLElement | null; cards: { name: string; canvas: HTMLCanvasElement }[] } | null>(null)

const KEY = `nitomatch.football.export.${props.match}`
const state: Record<string, Ref<unknown>> = { template, sections, metrics, format, who, picked, title, subtitle }
onMounted(async () => {
  try {
    const found = await api.results(props.match)
    for (const p of found.match.players) p.stats = derived(p.stats)
    data.value = found
    title.value = found.name || props.match
    subtitle.value = [
      longDate(found.date || found.match.match.date),
      t('football.nPlayers', found.match.players.length),
    ]
      .filter(Boolean)
      .join(' · ')
    try {
      // the last choices for this match, on this browser
      const last = JSON.parse(localStorage.getItem(KEY) || 'null') as Record<string, unknown> | null
      if (last) {
        for (const [k, v] of Object.entries(last)) if (state[k] && v != null) state[k].value = v
      }
    } catch {
      /* private window: defaults */
    }
  } catch (e) {
    error.value = (e as Error).message
  }
  api
    .templates()
    .then((list) => {
      saved.value = list
    })
    .catch(() => {})
})
watch(
  Object.values(state),
  () => {
    try {
      localStorage.setItem(KEY, JSON.stringify(Object.fromEntries(Object.entries(state).map(([k, v]) => [k, v.value]))))
    } catch {
      /* not kept */
    }
  },
  { deep: true },
)

const teams = computed(() => data.value?.teams || [])
const all = computed(() => data.value?.match.players || [])
const short = computed(() => shortLabels(Object.fromEntries(all.value.map((p) => [p.id, p]))))
const label = (p: { id: string; name?: string | null } | undefined) =>
  p?.name || (p ? short.value[p.id] : '') || p?.id || '?'
const teamName = (id: string | null | undefined) => teams.value.find((x) => x.id === id)?.name || t('football.noTeam')
const ballDone = computed(() => all.value.some((p) => p.stats.passes != null))
const players = computed<PlayerStats[]>(() =>
  all.value.filter(
    (p) => who.value === 'all' || (who.value === 'pick' ? picked.value.includes(p.id) : p.team === who.value),
  ),
)
const ordered = computed(() => SECTIONS.map((s) => s.id).filter((id) => sections.value.includes(id)))
const models = computed<Template[]>(() => [...TEMPLATES, ...saved.value])
const current = computed(() => models.value.find((m) => m.name === template.value))
const changed = computed(() => {
  const m = current.value
  return !m || [...m.sections].sort().join() !== [...sections.value].sort().join() || m.format !== format.value
})

function use(model: Template) {
  template.value = model.name
  sections.value = [...model.sections]
  metrics.value = [...(model.metrics || [])]
  format.value = model.format || 'html'
  if (model.who && (model.who === 'all' || teams.value.some((x) => x.id === model.who))) who.value = model.who
  said.value = ''
}
/** a list with `id` taken out when it is in, put in when it is not (in a template a ref is its value: the list
 * itself is given, and what comes back is assigned) */
const flip = (list: string[], id: string) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id])
function pickAll(on: boolean) {
  picked.value = on ? all.value.map((p) => p.id) : []
}
function choosePick() {
  who.value = 'pick'
  if (!picked.value.length) pickAll(true)
}

async function saveModel() {
  error.value = ''
  try {
    saved.value = await api.saveTemplate({
      name: newName.value,
      sections: ordered.value,
      metrics: metrics.value,
      format: format.value,
      who: who.value === 'pick' ? 'all' : who.value,
    })
    template.value = newName.value.trim()
    naming.value = false
    said.value = t('football.exporter.templateSaved', { name: template.value })
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function removeModel(name: string) {
  try {
    saved.value = await api.deleteTemplate(name)
  } catch (e) {
    error.value = (e as Error).message
  }
}
function startNaming() {
  naming.value = true
  newName.value = changed.value || current.value?.builtin ? '' : template.value
}

async function run() {
  if (!data.value) return
  if (
    !players.value.length &&
    sections.value.some((s) => ['ranking', 'zones', 'heatmaps', 'cards', 'table'].includes(s))
  ) {
    said.value = t('football.exporter.pickPlayer')
    return
  }
  const root = preview.value?.root
  if (!root) return
  busy.value = true
  said.value = ''
  error.value = ''
  const name = `nitomatch-${slug(title.value)}`
  try {
    if (format.value === 'html') {
      download(new Blob([reportHtml(root, title.value)], { type: 'text/html' }), `${name}.html`)
    } else if (format.value === 'pdf') {
      printHtml(reportHtml(root, title.value))
    } else if (format.value === 'images') {
      download(await reportImages(root, preview.value?.cards || []), `${name}-images.zip`)
    } else if (format.value === 'json') {
      downloadJson(
        reportJson(data.value.match, {
          players: players.value,
          sections: ordered.value,
          title: title.value,
          template: template.value,
        }),
        `${name}.json`,
      )
    } else if (format.value === 'csv') {
      download(
        await reportCsv({
          players: players.value,
          events: data.value.match.events || [],
          teamName,
          label: (p) => label(all.value.find((q) => q.id === p.id) || p),
          ballDone: ballDone.value,
        }),
        `${name}-tables.zip`,
      )
    }
    said.value = t(`football.exporter.done.${format.value}`)
  } catch (e) {
    error.value = t('football.exporter.failed', { msg: (e as Error).message })
  } finally {
    busy.value = false
  }
}
const formatLabel = computed(() =>
  FORMATS.includes(format.value as never) ? t(`football.report.format.${format.value}.label`) : '',
)
</script>

<template>
  <div class="fb export">
    <div class="stack">
      <h2>{{ t('football.exporter.title') }}</h2>
      <small>{{ t('football.exporter.help') }}</small>
    </div>
    <ExchangePanel :match="match" />
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!data && !error" class="muted">{{ t('football.loading') }}</p>
    <div v-if="data" class="layout">
      <aside class="controls">
        <section class="panel">
          <h3>1. {{ t('football.exporter.template') }}</h3>
          <div class="models">
            <div v-for="m in models" :key="m.name" class="model">
              <button class="btn sm" :class="{ primary: template === m.name }" @click="use(m)">
                {{ templateLabel(m) }}
              </button>
              <button
                v-if="!m.builtin"
                class="btn ghost sm x"
                :aria-label="t('football.exporter.deleteTemplate', { name: m.name })"
                @click="removeModel(m.name)"
              >
                ✕
              </button>
            </div>
          </div>
          <small v-if="changed && current" class="muted">{{
            t('football.exporter.changed', { name: templateLabel(current) })
          }}</small>
        </section>

        <section class="panel">
          <h3>2. {{ t('football.exporter.content') }}</h3>
          <label v-for="s in SECTIONS" :key="s.id" class="option" :class="{ off: s.ball && !ballDone }">
            <input type="checkbox" :checked="sections.includes(s.id)" @change="sections = flip(sections, s.id)" />
            <span class="stack tight">
              <b>{{ t(`football.report.section.${s.id}.label`) }}</b>
              <small>{{
                s.ball && !ballDone ? t('football.exporter.notComputed') : t(`football.report.section.${s.id}.text`)
              }}</small>
            </span>
          </label>
          <div v-if="sections.includes('ranking')" class="stack tight">
            <small
              ><b>{{ t('football.exporter.rankings') }}</b></small
            >
            <div class="row">
              <button
                v-for="m in METRICS.filter((x) => ballDone || !x.ball)"
                :key="m.key"
                class="btn sm"
                :class="{ primary: metrics.includes(m.key) }"
                @click="metrics = flip(metrics, m.key)"
              >
                {{ metricLabel(m.key) }}
              </button>
            </div>
          </div>
        </section>

        <section class="panel">
          <h3>3. {{ t('football.exporter.players') }}</h3>
          <div class="seg sm" role="group" :aria-label="t('football.exporter.players')">
            <button :class="{ on: who === 'all' }" @click="who = 'all'">{{ t('football.all') }}</button>
            <button v-for="x in teams" :key="x.id" :class="{ on: who === x.id }" @click="who = x.id">
              {{ x.name }}
            </button>
            <button :class="{ on: who === 'pick' }" @click="choosePick">{{ t('football.exporter.pick') }}</button>
          </div>
          <div v-if="who === 'pick'" class="stack tight">
            <div class="row">
              <button
                v-for="p in all"
                :key="p.id"
                class="btn sm"
                :class="{ primary: picked.includes(p.id) }"
                @click="picked = flip(picked, p.id)"
              >
                {{ label(p) }}
              </button>
            </div>
            <div class="row">
              <button class="btn ghost sm" @click="pickAll(true)">{{ t('football.all') }}</button>
              <button class="btn ghost sm" @click="pickAll(false)">{{ t('football.exporter.nobody') }}</button>
            </div>
          </div>
          <small class="muted">{{ t('football.exporter.inReport', players.length) }}</small>
        </section>

        <section class="panel">
          <h3>4. {{ t('football.exporter.titleStep') }}</h3>
          <label class="field"
            >{{ t('football.exporter.titleField') }}<input v-model="title" type="text" maxlength="80"
          /></label>
          <label class="field">
            {{ t('football.exporter.subtitle') }}
            <input v-model="subtitle" type="text" maxlength="120" :placeholder="t('football.exporter.subtitleHelp')" />
          </label>
        </section>

        <section class="panel">
          <h3>5. {{ t('football.exporter.format') }}</h3>
          <label v-for="f in FORMATS" :key="f" class="option">
            <input v-model="format" type="radio" name="format" :value="f" />
            <span class="stack tight">
              <b>{{ t(`football.report.format.${f}.label`) }}</b><small>{{
                t(`football.report.format.${f}.text`)
              }}</small>
            </span>
          </label>
          <button class="btn primary big" :disabled="busy" @click="run">
            {{ busy ? t('football.exporter.preparing') : `${t('football.exporter.export')} · ${formatLabel}` }}
          </button>
          <p v-if="said" class="notice">{{ said }}</p>
          <div v-if="naming" class="row">
            <input
              v-model="newName"
              type="text"
              maxlength="60"
              :placeholder="t('football.exporter.templateName')"
              :aria-label="t('football.exporter.templateName')"
              @keyup.enter="saveModel"
            />
            <button class="btn sm" :disabled="!newName.trim()" @click="saveModel">{{ t('football.save') }}</button>
          </div>
          <button v-else class="btn ghost sm" @click="startNaming">{{ t('football.exporter.saveTemplate') }}</button>
        </section>
      </aside>

      <section class="paper" :aria-label="t('football.exporter.preview')">
        <ReportPreview
          ref="preview"
          :data="data"
          :sections="ordered"
          :players="players"
          :title="title"
          :subtitle="subtitle"
          :metrics="metrics"
        />
      </section>
    </div>
  </div>
</template>

<style scoped>
.layout {
  display: grid;
  grid-template-columns: 340px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}
.controls {
  display: grid;
  gap: 12px;
  position: sticky;
  top: 64px;
  max-height: calc(100vh - 76px);
  overflow-y: auto;
  padding-right: 2px;
}
.controls .panel {
  gap: 10px;
}
.models {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.model {
  display: inline-flex;
}
.model .x {
  padding: 0 8px;
}
.option {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  line-height: 1.35;
  cursor: pointer;
}
.option.off {
  opacity: 0.55;
}
.option small {
  font-size: 12px;
}
.option input {
  accent-color: var(--accent);
  width: 16px;
  height: 16px;
  margin-top: 3px;
  flex: none;
}
.tight {
  gap: 2px;
}
.big {
  min-height: 46px;
  font-size: 15px;
}
/* the report is a sheet of paper on the app's dark page */
.paper {
  background: #1b2732;
  border-radius: var(--radius);
  padding: 16px;
  min-width: 0;
  border: 1px solid var(--line);
}
.paper :deep(.report) {
  box-shadow: 0 2px 14px rgba(0, 0, 0, 0.4);
  border-radius: 6px;
}
@media (max-width: 900px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .controls {
    position: static;
    max-height: none;
    overflow: visible;
  }
  .paper {
    padding: 8px;
  }
}
</style>
