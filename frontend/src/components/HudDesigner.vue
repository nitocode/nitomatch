<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type Corner, type HudSettings, type HudTemplate, type HudTheme, type Mode } from '../lib/api'
import { ELEMENT_GROUPS, PALETTES, PRESETS, playerColors, withDefaults } from '../lib/hud'

const hud = defineModel<HudSettings>({ required: true })
/** demo: no server (no saved templates, the logo stays in the browser) */
const props = defineProps<{ mode: Mode; teamNames: string[]; playerNames: string[]; demo?: boolean }>()
const { t } = useI18n()

type Tab = 'models' | 'style' | 'elements' | 'club'
const tab = ref<Tab>('models')
const templates = ref<HudTemplate[]>([])
const templateName = ref('')
const savedMsg = ref('')
const busy = ref(false)
const error = ref('')
const logoInput = ref<HTMLInputElement>()

onMounted(() => {
  if (!props.demo) loadTemplates()
})
const logoSrc = (id: string) => (id.startsWith('data:') ? id : api.assetUrl(id))
async function loadTemplates() {
  try {
    templates.value = await api.templates()
  } catch {
    templates.value = []
  }
}

const THEMES: HudTheme[] = ['esport', 'broadcast', 'minimal']
const CORNERS: Corner[] = ['TL', 'TR', 'BL', 'BR']
const pps = computed(() => (props.mode === 'singles' ? 1 : 2))
const colors = computed(() => playerColors(hud.value, props.mode))
const slotName = (k: number) => props.playerNames[k]?.trim() || (k < pps.value ? `A${k + 1}` : `B${k - pps.value + 1}`)
const teamLabel = (side: number) => props.teamNames[side]?.trim() || t(side === 0 ? 'setup.teamA' : 'setup.teamB')

function applyPreset(key: string) {
  const p = PRESETS.find((x) => x.key === key)
  if (p) Object.assign(hud.value, p.apply(hud.value))
}
function applyTemplate(tpl: HudTemplate) {
  Object.assign(hud.value, withDefaults(tpl.hud, hud.value.lang), { lang: hud.value.lang })
}
async function saveTemplate() {
  const name = templateName.value.trim()
  if (!name) return
  busy.value = true
  error.value = ''
  try {
    templates.value = await api.saveTemplate(name, { ...hud.value })
    savedMsg.value = t('hud.saved', { name })
    templateName.value = ''
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
async function removeTemplate(name: string) {
  if (!window.confirm(t('hud.confirmDelete', { name }))) return
  try {
    templates.value = await api.deleteTemplate(name)
  } catch (e) {
    error.value = (e as Error).message
  }
}

function setPlayerColor(k: number, value: string) {
  const list = colors.value.slice()
  list[k] = value
  hud.value.player_colors = list
}
function setTeamColor(side: number, value: string) {
  const list = [...hud.value.team_colors] as [string, string]
  list[side] = value
  hud.value.team_colors = list
}
function usePalette(p: (typeof PALETTES)[number]) {
  Object.assign(hud.value, { accent: p.accent, panel: p.panel, text: p.text })
}

async function onLogo(e: Event) {
  const file = (e.target as HTMLInputElement).files?.[0]
  if (!file) return
  busy.value = true
  error.value = ''
  try {
    if (props.demo) hud.value.logo = await readDataUrl(file)
    else hud.value.logo = (await api.uploadLogo(file)).id
  } catch (err) {
    error.value = (err as Error).message
  } finally {
    busy.value = false
    if (logoInput.value) logoInput.value.value = ''
  }
}
function readDataUrl(file: File): Promise<string> {
  return new Promise((ok, ko) => {
    const r = new FileReader()
    r.onload = () => ok(String(r.result))
    r.onerror = () => ko(r.error)
    r.readAsDataURL(file)
  })
}
const pct = (v: number) => `${Math.round(v * 100)} %`
</script>

<template>
  <div class="designer">
    <!-- the video is often made for other people than who makes it: its language is its own -->
    <div class="lang">
      <div class="row between">
        <span class="label">{{ t('setup.hudLang') }}</span>
        <div class="seg" role="group" :aria-label="t('setup.hudLang')">
          <button :class="{ on: hud.lang === 'fr' }" :aria-pressed="hud.lang === 'fr'" @click="hud.lang = 'fr'">
            Français
          </button>
          <button :class="{ on: hud.lang === 'en' }" :aria-pressed="hud.lang === 'en'" @click="hud.lang = 'en'">
            English
          </button>
        </div>
      </div>
      <p class="small muted">{{ t('setup.hudLangHint') }}</p>
    </div>
    <nav class="dtabs" role="tablist">
      <button
        v-for="k in ['models', 'style', 'elements', 'club'] as const"
        :key="k"
        role="tab"
        :class="{ on: tab === k }"
        @click="tab = k"
      >
        {{ t(`hud.tab.${k}`) }}
      </button>
    </nav>

    <!-- ready-made and saved HUDs -->
    <section v-if="tab === 'models'" class="dpanel">
      <p class="small muted">{{ t('hud.presetsHelp') }}</p>
      <div class="presets">
        <button v-for="p in PRESETS" :key="p.key" class="preset" @click="applyPreset(p.key)">
          <b>{{ t(`hud.preset.${p.key}.name`) }}</b>
          <span class="small muted">{{ t(`hud.preset.${p.key}.desc`) }}</span>
        </button>
      </div>
      <template v-if="!demo">
        <h4>{{ t('hud.myTemplates') }}</h4>
        <ul v-if="templates.length" class="tpls">
          <li v-for="tpl in templates" :key="tpl.name">
            <span class="tpl-swatch" :style="{ background: tpl.hud.panel, borderColor: tpl.hud.accent }">
              <img v-if="tpl.hud.logo" :src="api.assetUrl(tpl.hud.logo)" alt="" />
            </span>
            <span class="tpl-name">{{ tpl.name }}</span>
            <button class="btn sm" @click="applyTemplate(tpl)">{{ t('hud.apply') }}</button>
            <button
              class="btn sm ghost danger"
              :aria-label="t('hud.delete')"
              :title="t('hud.delete')"
              @click="removeTemplate(tpl.name)"
            >
              ✕
            </button>
          </li>
        </ul>
        <p v-else class="small muted">{{ t('hud.noTemplates') }}</p>
        <div class="save">
          <input
            v-model="templateName"
            type="text"
            maxlength="40"
            :placeholder="t('hud.templateName')"
            @keyup.enter="saveTemplate"
          />
          <button class="btn sm" :disabled="!templateName.trim() || busy" @click="saveTemplate">
            {{ t('hud.save') }}
          </button>
        </div>
        <p v-if="savedMsg" class="small ok">{{ savedMsg }}</p>
      </template>
    </section>

    <!-- look -->
    <section v-if="tab === 'style'" class="dpanel">
      <div class="field">
        <span class="label">{{ t('hud.theme') }}</span>
        <div class="themes">
          <button
            v-for="th in THEMES"
            :key="th"
            :class="['theme', th, { on: hud.theme === th }]"
            @click="hud.theme = th"
          >
            <span class="thumb" :style="{ '--a': hud.accent, '--p': hud.panel, '--x': hud.text }"><i /><i /><i /></span>
            <span class="small">{{ t(`hud.themes.${th}`) }}</span>
          </button>
        </div>
      </div>
      <div class="field">
        <span class="label">{{ t('hud.palette') }}</span>
        <div class="palettes">
          <button
            v-for="p in PALETTES"
            :key="p.key"
            class="palette"
            :class="{ on: hud.accent === p.accent && hud.panel === p.panel }"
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
        <label v-for="c in ['accent', 'panel', 'text', 'shuttle_color'] as const" :key="c" class="color">
          <input v-model="hud[c]" type="color" />
          <span class="small">{{ t(`hud.color.${c}`) }}</span>
        </label>
      </div>
      <div class="field">
        <span class="label"
          >{{ t('hud.opacity') }} <span class="muted">{{ pct(hud.opacity) }}</span></span
        >
        <input v-model.number="hud.opacity" type="range" min="0.2" max="1" step="0.05" />
      </div>
      <div class="field">
        <span class="label"
          >{{ t('hud.size') }} <span class="muted">{{ pct(hud.scale) }}</span></span
        >
        <input v-model.number="hud.scale" type="range" min="0.6" max="1.6" step="0.05" />
      </div>
      <div class="field">
        <div class="row between">
          <span class="label">{{ t('hud.playerColors') }}</span>
          <div class="seg">
            <button :class="{ on: hud.color_by === 'player' }" @click="hud.color_by = 'player'">
              {{ t('hud.byPlayer') }}
            </button>
            <button :class="{ on: hud.color_by === 'team' }" @click="hud.color_by = 'team'">
              {{ t('hud.byTeam') }}
            </button>
          </div>
        </div>
        <div v-if="hud.color_by === 'player'" class="colors">
          <label v-for="(c, k) in colors" :key="k" class="color">
            <input type="color" :value="c" @input="setPlayerColor(k, ($event.target as HTMLInputElement).value)" />
            <span class="small">{{ slotName(k) }}</span>
          </label>
        </div>
        <div v-else class="colors">
          <label v-for="side in [0, 1]" :key="side" class="color">
            <input
              type="color"
              :value="hud.team_colors[side]"
              @input="setTeamColor(side, ($event.target as HTMLInputElement).value)"
            />
            <span class="small">{{ teamLabel(side) }}</span>
          </label>
        </div>
      </div>
    </section>

    <!-- what is shown -->
    <section v-if="tab === 'elements'" class="dpanel">
      <div v-for="g in ELEMENT_GROUPS" :key="g.key" class="group" :class="{ off: !hud[g.master] }">
        <label class="check master">
          <input v-model="hud[g.master]" type="checkbox" />
          <span>
            <b>{{ t(`hud.groups.${g.key}`) }}</b>
            <span class="small muted desc">{{ t(`hud.groupsHelp.${g.key}`) }}</span>
          </span>
        </label>
        <div class="subs">
          <label v-for="k in g.items" :key="k" class="check small">
            <input v-model="hud[k]" type="checkbox" :disabled="!hud[g.master]" />
            {{ t(`hud.el.${k}`) }}
          </label>
        </div>
      </div>
      <h4>{{ t('hud.layout') }}</h4>
      <div class="row between">
        <span class="small">{{ t('hud.topbarPos') }}</span>
        <div class="seg">
          <button :class="{ on: hud.topbar_pos === 'left' }" @click="hud.topbar_pos = 'left'">
            {{ t('hud.left') }}
          </button>
          <button :class="{ on: hud.topbar_pos === 'center' }" @click="hud.topbar_pos = 'center'">
            {{ t('hud.center') }}
          </button>
        </div>
      </div>
      <div v-for="key in ['map_pos', 'cards_pos'] as const" :key="key" class="row between">
        <span class="small">{{ t(`hud.${key}`) }}</span>
        <div class="corners">
          <button :class="['auto', { on: hud[key] === 'auto' }]" @click="hud[key] = 'auto'">{{ t('hud.auto') }}</button>
          <div class="grid2">
            <button
              v-for="c in CORNERS"
              :key="c"
              :class="{ on: hud[key] === c }"
              :title="t(`hud.corner.${c}`)"
              :aria-label="t(`hud.corner.${c}`)"
              @click="hud[key] = c"
            />
          </div>
        </div>
      </div>
    </section>

    <!-- club branding -->
    <section v-if="tab === 'club'" class="dpanel">
      <p class="small muted">{{ t('hud.clubHelp') }}</p>
      <div class="field">
        <span class="label">{{ t('hud.clubName') }}</span>
        <input v-model="hud.club_name" type="text" maxlength="40" :placeholder="t('hud.clubNamePh')" />
      </div>
      <div class="field">
        <span class="label">{{ t('hud.logo') }}</span>
        <div class="logo-row">
          <span class="logo-box">
            <img v-if="hud.logo" :src="logoSrc(hud.logo)" :alt="t('hud.logo')" />
            <span v-else class="small muted">{{ t('hud.noLogo') }}</span>
          </span>
          <div class="logo-actions">
            <button class="btn sm" :disabled="busy" @click="logoInput?.click()">
              {{ hud.logo ? t('hud.changeLogo') : t('hud.addLogo') }}
            </button>
            <button v-if="hud.logo" class="btn sm ghost" @click="hud.logo = ''">{{ t('hud.removeLogo') }}</button>
          </div>
          <input ref="logoInput" type="file" accept="image/png,image/jpeg,image/webp" hidden @change="onLogo" />
        </div>
        <span class="small muted">{{ t('hud.logoHelp') }}</span>
      </div>
      <div class="row between">
        <span class="small">{{ t('hud.logoPos') }}</span>
        <div class="grid2">
          <button
            v-for="c in CORNERS"
            :key="c"
            :class="{ on: hud.logo_pos === c }"
            :title="t(`hud.corner.${c}`)"
            :aria-label="t(`hud.corner.${c}`)"
            @click="hud.logo_pos = c"
          />
        </div>
      </div>
      <template v-if="!demo">
        <p class="small muted">{{ t('hud.clubSave') }}</p>
        <button class="btn sm" @click="tab = 'models'">{{ t('hud.toTemplates') }}</button>
      </template>
    </section>
    <div v-if="error" class="error-box small">{{ error }}</div>
  </div>
</template>

<style scoped>
.designer {
  display: flex;
  flex-direction: column;
  gap: 12px;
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
.dpanel {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.dpanel p,
.lang p {
  margin: 0;
}
.lang {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
h4 {
  margin: 6px 0 0;
  font-size: 14px;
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
.tpl-swatch {
  width: 28px;
  height: 28px;
  border-radius: 4px;
  border: 2px solid;
  display: grid;
  place-items: center;
  overflow: hidden;
}
.tpl-swatch img {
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
  color: var(--accent-2);
}
.field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.label {
  font-size: 13px;
  font-weight: 600;
}
.row {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.row.between {
  justify-content: space-between;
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
/* tiny drawing of each theme */
.thumb {
  display: flex;
  gap: 3px;
  padding: 6px;
  border-radius: 3px;
  background: linear-gradient(135deg, #2f6d3a, #1c4a8a);
}
.thumb i {
  width: 18px;
  height: 14px;
  background: var(--p);
  opacity: 0.85;
  position: relative;
}
.theme.esport .thumb i {
  box-shadow: inset 2px 2px 0 -0px var(--a);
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
.color span {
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
.master span {
  display: flex;
  flex-direction: column;
}
.desc {
  font-weight: 400;
}
.subs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  padding-left: 26px;
}
.corners {
  display: flex;
  align-items: center;
  gap: 8px;
}
.corners .auto {
  border: 1px solid var(--line);
  background: transparent;
  color: var(--muted);
  font: inherit;
  font-size: 12px;
  padding: 3px 8px;
  border-radius: 4px;
  cursor: pointer;
}
.corners .auto.on {
  border-color: var(--accent);
  color: var(--accent);
}
.grid2 {
  display: grid;
  grid-template-columns: repeat(2, 22px);
  gap: 3px;
  padding: 3px;
  border: 1px solid var(--line);
  border-radius: 4px;
}
.grid2 button {
  width: 22px;
  height: 14px;
  border: 1px solid var(--line);
  border-radius: 2px;
  background: transparent;
  cursor: pointer;
  padding: 0;
}
.grid2 button.on {
  background: var(--accent);
  border-color: var(--accent);
}
.logo-row {
  display: flex;
  align-items: center;
  gap: 12px;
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
.logo-actions {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
</style>
