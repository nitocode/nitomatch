<script setup lang="ts">
// The HUD of a match: what its videos show over the picture and how, as badminton's HUD step. Ready-made looks
// and the looks saved by name (a club's colours and logo, for every match), the style (theme, palette,
// colours, size, opacity, the teams' colours), the elements (each layer, then its details, and the corners)
// and the club (name, logo, corner). Every change is seen on a picture of the match drawn by the server exactly
// as the video will be, and kept with the match: the Video tab makes its videos with it.
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { api as core } from '../../lib/api'
import { api, ralliesOf, type Corner, type HudLook, type HudTemplate, type MatchInfo } from '../lib/api'
import { clock } from '../lib/format'
import { GROUPS, LAST_LOOK, PALETTES, PRESETS, THEMES, defaultLook, lookOf, withDefaults } from '../lib/hud'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo }>()
const { t, locale } = useI18n()
const store = useResults()
const CORNERS: Corner[] = ['TL', 'TR', 'BL', 'BR']
const lang = (): 'fr' | 'en' => (locale.value === 'fr' ? 'fr' : 'en')

const look = ref<HudLook>(defaultLook(lang()))
const loaded = ref(false)
const tab = ref<'models' | 'style' | 'elements' | 'club'>('models')
const error = ref('')
const busy = ref(false)
const state = ref<'' | 'saving' | 'saved'>('')
const templates = ref<HudTemplate[]>([])
const templateName = ref('')
const savedMsg = ref('')
const logoInput = ref<HTMLInputElement | null>(null)

onMounted(async () => {
  try {
    const [kept, list] = await Promise.all([lookOf(props.match, lang()), api.templates().catch(() => [])])
    templates.value = list
    look.value = kept.look
  } catch (e) {
    error.value = (e as Error).message
  }
  await nextTick() // the HUD read is not a change: only what is changed from here on is saved
  loaded.value = true
})

// kept with the match a moment after the last change (a slider dragged saves once)
let saveTimer: number | undefined
watch(
  () => JSON.stringify(look.value),
  (now, before) => {
    if (!loaded.value || before === undefined) return
    clearTimeout(saveTimer)
    state.value = 'saving'
    saveTimer = window.setTimeout(async () => {
      try {
        await api.saveHud(props.match, JSON.parse(now))
        localStorage.setItem(LAST_LOOK, now)
        state.value = 'saved'
        error.value = ''
      } catch (e) {
        state.value = ''
        error.value = (e as Error).message
      }
    }, 500)
  },
)

// ---- models: ready-made looks, looks saved by name
function applyPreset(key: string) {
  const preset = PRESETS.find((p) => p.key === key)
  if (preset) look.value = { ...look.value, ...preset.apply() }
}
function applyTemplate(template: HudTemplate) {
  look.value = { ...withDefaults(template.hud, look.value.lang), lang: look.value.lang }
}
async function saveTemplate() {
  const name = templateName.value.trim()
  if (!name) return
  busy.value = true
  error.value = ''
  try {
    templates.value = await api.saveTemplate(name, { ...look.value })
    savedMsg.value = t('volleyball.hud.saved', { name })
    templateName.value = ''
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
async function removeTemplate(name: string) {
  if (!window.confirm(t('volleyball.hud.confirmDelete', { name }))) return
  try {
    templates.value = await api.deleteTemplate(name)
  } catch (e) {
    error.value = (e as Error).message
  }
}

// ---- style
function usePalette(p: (typeof PALETTES)[number]) {
  look.value = { ...look.value, accent: p.accent, panel: p.panel, text: p.text }
}
/** a team's colour on the video: the one chosen here, else the match's */
const teamColour = (side: 0 | 1) => look.value.team_colors[side] || props.info.teams[side ? 'B' : 'A'].color
function setTeamColour(side: 0 | 1, value: string) {
  const list = [...look.value.team_colors] as [string, string]
  list[side] = value
  look.value.team_colors = list
}
const pct = (v: number) => `${Math.round(v * 100)} %`

// ---- club
async function onLogo(e: Event) {
  const file = (e.target as HTMLInputElement).files?.[0]
  if (!file) return
  busy.value = true
  error.value = ''
  try {
    look.value.logo = (await core.uploadLogo(file)).id
  } catch (err) {
    error.value = (err as Error).message
  } finally {
    busy.value = false
    if (logoInput.value) logoInput.value.value = ''
  }
}

// ---- the preview: one picture of the match, drawn by the server as the video will be
const rallies = computed(() => ralliesOf(store.doc.value).filter((r) => !r.ignored))
const length = computed(() => props.info.duration_s || rallies.value.at(-1)?.end_t || 0)
const at = ref<number | null>(null)
const moment = computed(() => at.value ?? (rallies.value[0] ? rallies.value[0].t + 1.2 : length.value / 3))
const analysed = computed(() => props.info.status === 'analysed')
const picture = ref('')
const previewing = ref(false)
const previewError = ref('')
let pending: AbortController | null = null
let timer: number | undefined
async function refresh() {
  if (!analysed.value || !loaded.value) return
  pending?.abort()
  const mine = new AbortController()
  pending = mine
  previewing.value = true
  try {
    const blob = await api.previewRender(props.match, { ...look.value, scope: 'rallies' }, moment.value, mine.signal)
    if (mine.signal.aborted) return
    if (picture.value) URL.revokeObjectURL(picture.value)
    picture.value = URL.createObjectURL(blob)
    previewError.value = ''
  } catch (e) {
    if ((e as Error).name !== 'AbortError') previewError.value = (e as Error).message
  } finally {
    if (pending === mine) previewing.value = false
  }
}
watch(
  () => [JSON.stringify(look.value), moment.value, analysed.value, loaded.value],
  () => {
    clearTimeout(timer)
    timer = window.setTimeout(refresh, 220)
  },
  { immediate: true },
)
onUnmounted(() => {
  clearTimeout(timer)
  clearTimeout(saveTimer)
  pending?.abort()
  if (picture.value) URL.revokeObjectURL(picture.value)
})
function hop(step: 1 | -1) {
  const now = moment.value
  const list = rallies.value
  const next =
    step > 0 ? list.find((r) => r.t + 1.2 > now + 0.5) : [...list].reverse().find((r) => r.t + 1.2 < now - 0.5)
  if (next) at.value = next.t + 1.2
}
</script>

<template>
  <div class="stack big">
    <p v-if="!analysed" class="notice warn">
      {{ t('volleyball.needAnalysis') }}
      <RouterLink :to="{ name: 'volleyball-match', params: { id: match, tab: 'analysis' } }">
        {{ t('volleyball.toAnalysis') }} →
      </RouterLink>
    </p>
    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('volleyball.hud.title') }}</h2>
          <small>{{ t('volleyball.hud.help') }}</small>
        </div>
        <small class="state" :class="state">{{ state ? t(`volleyball.hud.state.${state}`) : '' }}</small>
      </header>

      <div class="layout">
        <div class="designer">
          <!-- the video is often made for other people than who makes it: its language is its own -->
          <div class="field-row">
            <span class="name">{{ t('volleyball.hud.lang') }}</span>
            <div class="seg sm" role="group" :aria-label="t('volleyball.hud.lang')">
              <button type="button" :class="{ on: look.lang === 'fr' }" @click="look.lang = 'fr'">Français</button>
              <button type="button" :class="{ on: look.lang === 'en' }" @click="look.lang = 'en'">English</button>
            </div>
          </div>
          <nav class="dtabs" role="tablist">
            <button
              v-for="k in ['models', 'style', 'elements', 'club'] as const"
              :key="k"
              type="button"
              role="tab"
              :aria-selected="tab === k"
              :class="{ on: tab === k }"
              @click="tab = k"
            >
              {{ t(`volleyball.hud.tab.${k}`) }}
            </button>
          </nav>

          <!-- ready-made and saved HUDs -->
          <section v-if="tab === 'models'" class="dpanel">
            <small class="muted">{{ t('volleyball.hud.presetsHelp') }}</small>
            <div class="presets">
              <button v-for="p in PRESETS" :key="p.key" type="button" class="preset" @click="applyPreset(p.key)">
                <b>{{ t(`volleyball.hud.preset.${p.key}.name`) }}</b>
                <small class="muted">{{ t(`volleyball.hud.preset.${p.key}.desc`) }}</small>
              </button>
            </div>
            <h4>{{ t('volleyball.hud.myTemplates') }}</h4>
            <ul v-if="templates.length" class="tpls">
              <li v-for="tpl in templates" :key="tpl.name">
                <span class="swatch" :style="{ background: tpl.hud.panel, borderColor: tpl.hud.accent }">
                  <img v-if="tpl.hud.logo" :src="core.assetUrl(tpl.hud.logo)" alt="" />
                </span>
                <span class="tpl-name">{{ tpl.name }}</span>
                <button class="btn sm" type="button" @click="applyTemplate(tpl)">
                  {{ t('volleyball.hud.apply') }}
                </button>
                <button
                  class="btn sm ghost danger"
                  type="button"
                  :aria-label="t('volleyball.delete')"
                  :title="t('volleyball.delete')"
                  @click="removeTemplate(tpl.name)"
                >
                  ✕
                </button>
              </li>
            </ul>
            <small v-else class="muted">{{ t('volleyball.hud.noTemplates') }}</small>
            <div class="save">
              <input
                v-model="templateName"
                type="text"
                maxlength="40"
                :placeholder="t('volleyball.hud.templateName')"
                @keyup.enter="saveTemplate"
              />
              <button class="btn sm" type="button" :disabled="!templateName.trim() || busy" @click="saveTemplate">
                {{ t('volleyball.hud.save') }}
              </button>
            </div>
            <small v-if="savedMsg" class="ok">{{ savedMsg }}</small>
          </section>

          <!-- look -->
          <section v-if="tab === 'style'" class="dpanel">
            <div class="field">
              <span class="name">{{ t('volleyball.hud.theme') }}</span>
              <div class="themes">
                <button
                  v-for="th in THEMES"
                  :key="th"
                  type="button"
                  :class="['theme', th, { on: look.theme === th }]"
                  :aria-pressed="look.theme === th"
                  @click="look.theme = th"
                >
                  <span class="thumb" :style="{ '--a': look.accent, '--p': look.panel }"><i /><i /><i /></span>
                  <small>{{ t(`volleyball.hud.themes.${th}`) }}</small>
                </button>
              </div>
            </div>
            <div class="field">
              <span class="name">{{ t('volleyball.hud.palette') }}</span>
              <div class="palettes">
                <button
                  v-for="p in PALETTES"
                  :key="p.key"
                  type="button"
                  class="palette"
                  :class="{ on: look.accent === p.accent && look.panel === p.panel }"
                  :title="t(`hud.palettes.${p.key}`)"
                  :aria-label="t(`hud.palettes.${p.key}`)"
                  :style="{ background: p.panel, borderColor: p.accent }"
                  @click="usePalette(p)"
                >
                  <i :style="{ background: p.accent }" />
                </button>
              </div>
            </div>
            <div class="colors">
              <label v-for="c in ['accent', 'panel', 'text', 'ball_color'] as const" :key="c" class="color">
                <input v-model="look[c]" type="color" />
                <small>{{ t(`volleyball.hud.color.${c}`) }}</small>
              </label>
            </div>
            <div class="field">
              <span class="name">{{ t('volleyball.hud.teamColors') }}</span>
              <div class="colors">
                <label v-for="side in [0, 1] as const" :key="side" class="color">
                  <input
                    type="color"
                    :value="teamColour(side)"
                    @input="setTeamColour(side, ($event.target as HTMLInputElement).value)"
                  />
                  <small>{{ info.teams[side ? 'B' : 'A'].name }}</small>
                </label>
              </div>
              <button
                v-if="look.team_colors[0] || look.team_colors[1]"
                class="btn sm ghost"
                type="button"
                @click="look.team_colors = ['', '']"
              >
                {{ t('volleyball.hud.matchColors') }}
              </button>
            </div>
            <label class="field">
              <span class="name">
                {{ t('volleyball.hud.opacity') }} <span class="muted">{{ pct(look.opacity) }}</span>
              </span>
              <input v-model.number="look.opacity" type="range" min="0.2" max="1" step="0.05" />
            </label>
            <label class="field">
              <span class="name">
                {{ t('volleyball.hud.scale') }} <span class="muted">{{ pct(look.scale) }}</span>
              </span>
              <input v-model.number="look.scale" type="range" min="0.6" max="1.6" step="0.05" />
            </label>
          </section>

          <!-- what is shown -->
          <section v-if="tab === 'elements'" class="dpanel">
            <div v-for="g in GROUPS" :key="g.key" class="group" :class="{ off: !look[g.key] }">
              <label class="check master">
                <input v-model="look[g.key]" type="checkbox" />
                <span class="stack tight">
                  <b>{{ t(`volleyball.hud.el.${g.key}`) }}</b>
                  <small class="muted">{{ t(`volleyball.hud.elHelp.${g.key}`) }}</small>
                </span>
              </label>
              <div v-if="g.items.length" class="subs">
                <label v-for="k in g.items" :key="k" class="check">
                  <input v-model="look[k]" type="checkbox" :disabled="!look[g.key]" />
                  <small>{{ t(`volleyball.hud.el.${k}`) }}</small>
                </label>
              </div>
            </div>
            <h4>{{ t('volleyball.hud.layout') }}</h4>
            <div v-for="key in ['score_pos', 'plan_pos'] as const" :key="key" class="field-row between">
              <small>{{ t(`volleyball.hud.${key}`) }}</small>
              <div class="corners" role="group" :aria-label="t(`volleyball.hud.${key}`)">
                <button
                  v-for="c in CORNERS"
                  :key="c"
                  type="button"
                  :class="{ on: look[key] === c }"
                  :title="t(`volleyball.video.corner.${c}`)"
                  :aria-label="t(`volleyball.video.corner.${c}`)"
                  :aria-pressed="look[key] === c"
                  @click="look[key] = c"
                >
                  <span :class="['dot', c]"></span>
                </button>
              </div>
            </div>
            <small class="muted">{{ t('volleyball.hud.layoutHelp') }}</small>
          </section>

          <!-- the club -->
          <section v-if="tab === 'club'" class="dpanel">
            <small class="muted">{{ t('volleyball.hud.clubHelp') }}</small>
            <label class="field">
              <span class="name">{{ t('volleyball.hud.clubName') }}</span>
              <input
                v-model="look.club_name"
                type="text"
                maxlength="40"
                :placeholder="t('volleyball.hud.clubNamePh')"
              />
            </label>
            <div class="field">
              <span class="name">{{ t('volleyball.hud.logo') }}</span>
              <div class="logo-row">
                <span class="logo-box">
                  <img v-if="look.logo" :src="core.assetUrl(look.logo)" :alt="t('volleyball.hud.logo')" />
                  <small v-else class="muted">{{ t('volleyball.hud.noLogo') }}</small>
                </span>
                <div class="row">
                  <button class="btn sm" type="button" :disabled="busy" @click="logoInput?.click()">
                    {{ look.logo ? t('volleyball.hud.changeLogo') : t('volleyball.hud.addLogo') }}
                  </button>
                  <button v-if="look.logo" class="btn sm ghost" type="button" @click="look.logo = ''">
                    {{ t('volleyball.hud.removeLogo') }}
                  </button>
                </div>
                <input ref="logoInput" type="file" accept="image/png,image/jpeg,image/webp" hidden @change="onLogo" />
              </div>
              <small class="muted">{{ t('volleyball.hud.logoHelp') }}</small>
            </div>
            <div class="field-row between">
              <small>{{ t('volleyball.hud.logo_pos') }}</small>
              <div class="corners" role="group" :aria-label="t('volleyball.hud.logo_pos')">
                <button
                  v-for="c in CORNERS"
                  :key="c"
                  type="button"
                  :class="{ on: look.logo_pos === c }"
                  :title="t(`volleyball.video.corner.${c}`)"
                  :aria-label="t(`volleyball.video.corner.${c}`)"
                  :aria-pressed="look.logo_pos === c"
                  @click="look.logo_pos = c"
                >
                  <span :class="['dot', c]"></span>
                </button>
              </div>
            </div>
            <small class="muted">{{ t('volleyball.hud.clubSave') }}</small>
            <button class="btn sm" type="button" @click="tab = 'models'">{{ t('volleyball.hud.toTemplates') }}</button>
          </section>
          <p v-if="error" class="error-box">{{ error }}</p>
        </div>

        <div class="preview stack tight">
          <div class="frame" :class="{ busy: previewing }">
            <img v-if="picture" :src="picture" :alt="t('volleyball.video.preview')" />
            <p v-else class="muted">
              {{ analysed ? t('volleyball.video.previewLoading') : t('volleyball.hud.previewLater') }}
            </p>
          </div>
          <div v-if="analysed" class="field-row">
            <button class="btn sm" type="button" :title="t('volleyball.video.prevRally')" @click="hop(-1)">⏮</button>
            <input
              class="grow"
              type="range"
              min="0"
              :max="length"
              step="0.1"
              :value="moment"
              :aria-label="t('volleyball.video.moment')"
              @input="at = Number(($event.target as HTMLInputElement).value)"
            />
            <button class="btn sm" type="button" :title="t('volleyball.video.nextRally')" @click="hop(1)">⏭</button>
            <small class="value">{{ clock(moment) }}</small>
          </div>
          <small>{{ previewError || t('volleyball.video.previewHelp') }}</small>
          <RouterLink
            v-if="analysed"
            class="btn primary"
            :to="{ name: 'volleyball-match', params: { id: match, tab: 'video' } }"
          >
            {{ t('volleyball.hud.toVideo') }} →
          </RouterLink>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.layout {
  display: grid;
  gap: 20px;
  grid-template-columns: minmax(0, 1fr);
  align-items: start;
}
@media (min-width: 980px) {
  .layout {
    grid-template-columns: minmax(320px, 400px) minmax(0, 1fr);
  }
  .preview {
    position: sticky;
    top: 12px;
  }
}
.designer,
.dpanel {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.state {
  color: var(--muted);
}
.state.saved {
  color: var(--accent-2, #5cf2a6);
}
.field-row {
  display: flex;
  align-items: center;
  gap: 8px 12px;
  flex-wrap: wrap;
}
.field-row.between {
  justify-content: space-between;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.name {
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
}
.row {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
h4 {
  margin: 4px 0 0;
  font-size: 14px;
}
.dtabs {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  overflow: hidden;
}
.dtabs button {
  border: 0;
  background: transparent;
  color: var(--muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 8px 4px;
  cursor: pointer;
}
.dtabs button.on {
  background: var(--accent);
  color: #04121c;
}
.presets {
  display: grid;
  gap: 8px;
}
.preset {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  text-align: left;
  padding: 9px 12px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--text);
  font: inherit;
  cursor: pointer;
}
.preset:hover {
  border-color: var(--accent);
}
.tpls {
  list-style: none;
  padding: 0;
  margin: 0;
  display: grid;
  gap: 6px;
}
.tpls li {
  display: grid;
  grid-template-columns: 28px 1fr auto auto;
  align-items: center;
  gap: 8px;
}
.swatch {
  width: 28px;
  height: 28px;
  border-radius: 4px;
  border: 2px solid;
  display: grid;
  place-items: center;
  overflow: hidden;
}
.swatch img {
  max-width: 22px;
  max-height: 22px;
}
.tpl-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 600;
}
.save {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 8px;
}
.ok {
  color: var(--accent-2, #5cf2a6);
}
.themes {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}
.theme {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 8px 4px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--text);
  font: inherit;
  cursor: pointer;
}
.theme.on {
  border-color: var(--accent);
  box-shadow: inset 0 0 0 1px var(--accent);
}
/* a tiny drawing of each theme */
.thumb {
  display: flex;
  gap: 3px;
  padding: 6px;
  border-radius: 3px;
  background: linear-gradient(135deg, #b5793a, #2f6aa8);
}
.thumb i {
  width: 18px;
  height: 14px;
  background: var(--p);
  opacity: 0.85;
}
.theme.esport .thumb i {
  box-shadow: inset 2px 2px 0 0 var(--a);
}
.theme.broadcast .thumb i {
  border-radius: 3px;
  border-top: 4px solid var(--a);
  opacity: 0.95;
}
.theme.minimal .thumb i {
  opacity: 0.5;
  border-bottom: 2px solid var(--a);
}
.palettes {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.palette {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  border: 3px solid;
  padding: 0;
  display: grid;
  place-items: center;
  cursor: pointer;
}
.palette i {
  width: 12px;
  height: 12px;
  border-radius: 50%;
}
.palette.on {
  outline: 2px solid var(--text);
  outline-offset: 2px;
}
.colors {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.color {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  cursor: pointer;
}
.color small {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
input[type='color'] {
  width: 34px;
  height: 28px;
  padding: 0;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: none;
  cursor: pointer;
  flex: none;
}
.group {
  border-top: 1px solid var(--line);
  padding-top: 6px;
}
.group.off .subs {
  opacity: 0.45;
}
.master {
  align-items: flex-start;
}
.master input {
  margin-top: 3px;
  flex: none;
}
.subs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 2px 12px;
  padding: 4px 0 0 26px;
}
.corners {
  display: grid;
  grid-template-columns: repeat(2, 34px);
  gap: 4px;
}
.corners button {
  height: 24px;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: transparent;
  position: relative;
  cursor: pointer;
  color: inherit;
}
.corners button.on {
  border-color: var(--accent, #4fd8ff);
  background: color-mix(in srgb, var(--accent, #4fd8ff) 18%, transparent);
}
.corners .dot {
  position: absolute;
  width: 10px;
  height: 7px;
  border-radius: 2px;
  background: currentColor;
  opacity: 0.8;
}
.dot.TL {
  top: 3px;
  left: 3px;
}
.dot.TR {
  top: 3px;
  right: 3px;
}
.dot.BL {
  bottom: 3px;
  left: 3px;
}
.dot.BR {
  bottom: 3px;
  right: 3px;
}
.logo-row {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.logo-box {
  width: 72px;
  height: 56px;
  border: 1px dashed var(--line);
  border-radius: var(--radius);
  display: grid;
  place-items: center;
  background: repeating-conic-gradient(#1a2633 0 25%, #121c26 0 50%) 0 0 / 12px 12px;
  text-align: center;
}
.logo-box img {
  max-width: 64px;
  max-height: 48px;
}
.preview .frame {
  position: relative;
  aspect-ratio: 16 / 9;
  background: #000;
  border-radius: var(--radius);
  overflow: hidden;
  display: grid;
  place-items: center;
}
.preview .frame img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  transition: opacity 0.15s;
}
.preview .frame.busy img {
  opacity: 0.85;
}
.preview .frame p {
  padding: 16px;
  text-align: center;
}
.grow {
  flex: 1;
}
.value {
  min-width: 48px;
  font-variant-numeric: tabular-nums;
}
</style>
