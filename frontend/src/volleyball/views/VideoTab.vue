<script setup lang="ts">
// The videos of a match made with its HUD (the HUD tab: what is drawn over the picture and how): the whole video,
// the rallies only (dead time cut) or the highlights. Each video made is kept: play, download, delete.
import { computed, inject, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import JobPanel from '../components/JobPanel.vue'
import { api, isRunning, type HudLook, type MatchInfo, type Render, type RenderOptions, type Scope } from '../lib/api'
import { madeAt, megabytes } from '../lib/format'
import { GROUPS, lookOf } from '../lib/hud'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t, locale } = useI18n()
const reload = inject<() => Promise<void>>('reload', async () => {})
const store = useResults()
const error = ref('')
const busy = ref(false)
const renders = ref<Render[]>([])
const playing = ref<string | null>(null)

const SCOPES: Scope[] = ['match', 'rallies', 'highlights']
const LAYERS = GROUPS.map((g) => g.key)
const scope = ref<Scope>(props.arg === 'highlights' ? 'highlights' : 'rallies')
const most = ref(10)
const look = ref<HudLook | null>(null)

const job = computed(() => (props.info.job?.kind === 'video' ? props.info.job : null))
const running = computed(() => isRunning(props.info.job))
const rendering = computed(() => isRunning(job.value))
const analysed = computed(() => props.info.status === 'analysed')
const highlights = computed(() => store.doc.value?.highlights.length ?? 0)

async function list() {
  try {
    renders.value = await api.renders(props.match)
  } catch (e) {
    error.value = (e as Error).message
  }
}
onMounted(async () => {
  list()
  try {
    look.value = (await lookOf(props.match, locale.value === 'fr' ? 'fr' : 'en')).look
  } catch (e) {
    error.value = (e as Error).message
  }
})
// a video just made joins the list
watch(rendering, (now, before) => {
  if (before && !now) list()
})

async function start() {
  if (!look.value) return
  busy.value = true
  error.value = ''
  try {
    const options: Partial<RenderOptions> = { ...look.value, scope: scope.value }
    if (scope.value === 'highlights') options.highlights_max = most.value
    await api.render(props.match, options)
    await reload()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
async function stop() {
  if (!job.value) return
  await api.cancel(job.value.id).catch((e) => (error.value = (e as Error).message))
  await reload()
}
async function remove(render: Render) {
  if (!confirm(t('volleyball.video.confirmDelete', { name: render.name }))) return
  try {
    await api.removeRender(props.match, render.name)
    if (playing.value === render.name) playing.value = null
    await list()
  } catch (e) {
    error.value = (e as Error).message
  }
}
/** what a HUD shows, in a few words */
const shows = (o: Partial<RenderOptions>) =>
  LAYERS.filter((k) => o[k])
    .map((k) => t(`volleyball.hud.el.${k}`))
    .join(' · ')
    .toLowerCase()
const summary = (o: RenderOptions | null | undefined) =>
  o ? [t(`volleyball.video.scope.${o.scope}`), shows(o)].filter(Boolean).join(' · ') : ''
</script>

<template>
  <div class="stack big">
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!analysed" class="notice warn">
      {{ t('volleyball.needAnalysis') }}
      <RouterLink :to="{ name: 'volleyball-match', params: { id: match, tab: 'analysis' } }">
        {{ t('volleyball.toAnalysis') }} →
      </RouterLink>
    </p>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('volleyball.video.title') }}</h2>
          <small>{{ t('volleyball.video.help') }}</small>
        </div>
      </header>

      <div class="field-row">
        <span class="name">{{ t('volleyball.video.what') }}</span>
        <div class="seg">
          <button v-for="s in SCOPES" :key="s" type="button" :class="{ on: scope === s }" @click="scope = s">
            {{ t(`volleyball.video.scope.${s}`) }}
          </button>
        </div>
        <small>{{ t(`volleyball.video.scopeHelp.${scope}`) }}</small>
      </div>
      <label v-if="scope === 'highlights'" class="field-row">
        <span class="name">{{ t('volleyball.video.max') }}</span>
        <input v-model.number="most" type="number" min="1" max="30" class="short" />
        <small>{{ t('volleyball.video.found', highlights) }}</small>
      </label>

      <div class="field-row hud">
        <span class="name">{{ t('volleyball.video.hud') }}</span>
        <span v-if="look" class="stack tight grow">
          <span>
            <span class="swatch" :style="{ background: look.panel, borderColor: look.accent }"></span>
            {{ t(`volleyball.hud.themes.${look.theme}`)
            }}<template v-if="look.club_name"> · {{ look.club_name }}</template> ·
            {{ look.lang === 'fr' ? 'Français' : 'English' }}
          </span>
          <small>{{ shows(look) || t('volleyball.video.nothingShown') }}</small>
        </span>
        <RouterLink class="btn sm" :to="{ name: 'volleyball-match', params: { id: match, tab: 'hud' } }">
          {{ t('volleyball.video.editHud') }} →
        </RouterLink>
      </div>

      <div class="row">
        <button v-if="rendering" class="btn danger" type="button" @click="stop">
          {{ t('volleyball.video.stop') }}
        </button>
        <button
          v-else
          class="btn primary"
          type="button"
          :disabled="!analysed || running || busy || !look"
          @click="start"
        >
          {{ t('volleyball.video.make') }}
        </button>
        <small v-if="running && !rendering">{{ t('volleyball.video.waitAnalysis') }}</small>
        <small v-else-if="!rendering">{{ t('volleyball.video.time') }}</small>
      </div>
      <JobPanel :job="job" />
    </section>

    <section class="panel">
      <header>
        <h2>{{ t('volleyball.video.made') }}</h2>
      </header>
      <p v-if="!renders.length" class="muted">{{ t('volleyball.video.none') }}</p>
      <ul v-else class="renders">
        <li v-for="r in renders" :key="r.name">
          <div class="spread">
            <div class="stack tight">
              <b>{{ r.name }}</b>
              <small>{{ madeAt(r.made) }} · {{ megabytes(r.size_mb) }} · {{ summary(r.options) }}</small>
            </div>
            <div class="row">
              <button class="btn sm" type="button" @click="playing = playing === r.name ? null : r.name">
                {{ playing === r.name ? t('volleyball.video.close') : '▶ ' + t('volleyball.video.play') }}
              </button>
              <a class="btn sm" :href="r.url" :download="r.name">⬇ {{ t('volleyball.download') }}</a>
              <button class="btn sm ghost danger" type="button" @click="remove(r)">{{ t('volleyball.delete') }}</button>
            </div>
          </div>
          <video v-if="playing === r.name" :src="r.url" controls autoplay playsinline></video>
        </li>
      </ul>
    </section>
  </div>
</template>

<style scoped>
.field-row {
  display: flex;
  align-items: center;
  gap: 10px 14px;
  flex-wrap: wrap;
}
.name {
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
  min-width: 110px;
}
.short {
  width: 90px;
}
.grow {
  flex: 1;
}
.hud {
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
.swatch {
  display: inline-block;
  width: 14px;
  height: 14px;
  border-radius: 3px;
  border: 2px solid;
  vertical-align: -2px;
  margin-right: 4px;
}
.renders {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 12px;
}
.renders li {
  display: grid;
  gap: 10px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--line);
}
.renders li:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}
.renders video {
  width: 100%;
  max-height: 70vh;
  border-radius: var(--radius);
  background: #000;
}
</style>
