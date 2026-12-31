<script setup lang="ts">
// Choosing the HUD of the video, as in badminton: ready-made HUDs and those saved by name, the style (theme, colours,
// opacity, size), what is shown and where, the club. `scene`: the moment the preview shows, which follows what is being
// set.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import {
  CORNERS,
  PALETTES,
  TABLE_HUD,
  THEMES,
  presetOf,
  withDefaults as filled,
  type HudKit,
  type HudOptions,
  type HudStore,
  type HudTemplate,
  type Scene,
} from '../lib/hud'

const hud = defineModel<HudOptions>({ required: true })
const scene = defineModel<Scene>('scene', { default: 'rally' })
const props = withDefaults(defineProps<{ names: readonly string[]; store: HudStore; kit?: HudKit }>(), {
  kit: () => TABLE_HUD,
})
const { t, te } = useI18n()
/** a text of the sport's own, else table tennis's */
const say = (key: string) =>
  t(props.kit.words && te(`${props.kit.words}.${key}`) ? `${props.kit.words}.${key}` : `tt.hud.${key}`)

const TABS = ['models', 'style', 'elements', 'club'] as const
const tab = ref<(typeof TABS)[number]>('models')
const templates = ref<HudTemplate[]>([])
const templateName = ref('')
const savedMsg = ref('')
const busy = ref(false)
const error = ref('')
const logoInput = ref<HTMLInputElement>()

const set = (changes: Partial<HudOptions>) => (hud.value = { ...hud.value, ...changes })
const player = (side: 0 | 1) => props.names[side]?.trim() || ['A', 'B'][side]
const chosen = computed(() => presetOf(hud.value, props.kit.presets))
const pct = (v: number) => `${Math.round(v * 100)} %`

/** runs a call to the store: one at a time, its refusal shown */
async function run(call: () => Promise<void>) {
  busy.value = true
  error.value = savedMsg.value = ''
  try {
    await call()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
onMounted(async () => {
  templates.value = await props.store.templates().catch(() => [])
})
// a HUD saved for a club is used on videos in either language: the language stays the one of this video
const applyTemplate = (tpl: HudTemplate) =>
  (hud.value = { ...filled(tpl.hud, hud.value.lang, props.kit.defaults), lang: hud.value.lang })
const saveTemplate = () =>
  run(async () => {
    const name = templateName.value.trim()
    if (!name) return
    templates.value = await props.store.save(name, hud.value)
    savedMsg.value = t('tt.hud.saved', { name })
    templateName.value = ''
  })
function removeTemplate(name: string) {
  if (!window.confirm(t('tt.hud.confirmDelete', { name }))) return
  void run(async () => void (templates.value = await props.store.remove(name)))
}
function setColor(side: 0 | 1, value: string) {
  set({ colors: side ? [hud.value.colors[0], value] : [value, hud.value.colors[1]] })
}
const onLogo = (e: Event) =>
  run(async () => {
    const input = e.target as HTMLInputElement
    const file = input.files?.[0]
    input.value = ''
    if (file && props.store.logo) set({ logo: await props.store.logo.send(file) })
  })
const said = (e: Event) => (e.target as HTMLInputElement).value
const checked = (e: Event) => (e.target as HTMLInputElement).checked
</script>

<template>
  <div class="designer">
    <!-- the video is often made for other people than who makes it: its language is its own -->
    <div class="between">
      <span class="head">{{ t('tt.hud.lang') }}</span>
      <div class="seg sm" role="group" :aria-label="t('tt.hud.lang')">
        <button
          type="button"
          :class="{ on: hud.lang === 'fr' }"
          :aria-pressed="hud.lang === 'fr'"
          @click="set({ lang: 'fr' })"
        >
          Français
        </button>
        <button
          type="button"
          :class="{ on: hud.lang === 'en' }"
          :aria-pressed="hud.lang === 'en'"
          @click="set({ lang: 'en' })"
        >
          English
        </button>
      </div>
    </div>
    <nav class="dtabs" role="tablist">
      <button
        v-for="k in TABS"
        :key="k"
        type="button"
        role="tab"
        :aria-selected="tab === k"
        :class="{ on: tab === k }"
        @click="tab = k"
      >
        {{ t(`tt.hud.tab.${k}`) }}
      </button>
    </nav>

    <!-- ready-made HUDs, and those saved -->
    <section v-if="tab === 'models'" class="dpanel">
      <small>{{ t('tt.hud.presetsHelp') }}</small>
      <button
        v-for="p in kit.presets"
        :key="p.key"
        type="button"
        class="preset"
        :class="{ on: chosen === p.key }"
        :aria-pressed="chosen === p.key"
        @click="set(p.look)"
      >
        <b>{{ say(`preset.${p.key}.name`) }}</b>
        <small>{{ say(`preset.${p.key}.desc`) }}</small>
      </button>
      <h4>{{ t('tt.hud.myTemplates') }}</h4>
      <ul v-if="templates.length" class="tpls">
        <li v-for="tpl in templates" :key="tpl.name">
          <span class="swatch" :style="{ background: tpl.hud.panel, borderColor: tpl.hud.accent }">
            <img v-if="tpl.hud.logo && store.logo" :src="store.logo.url(tpl.hud.logo)" alt="" />
          </span>
          <span class="tpl-name">{{ tpl.name }}</span>
          <button type="button" class="btn sm" @click="applyTemplate(tpl)">{{ t('tt.hud.apply') }}</button>
          <button
            type="button"
            class="btn sm ghost danger"
            :aria-label="t('tt.hud.delete', { name: tpl.name })"
            :title="t('tt.hud.delete', { name: tpl.name })"
            :disabled="busy"
            @click="removeTemplate(tpl.name)"
          >
            ✕
          </button>
        </li>
      </ul>
      <small v-else>{{ t('tt.hud.noTemplates') }}</small>
      <div class="save">
        <input
          v-model="templateName"
          type="text"
          maxlength="40"
          :placeholder="say('templateName')"
          :aria-label="t('tt.hud.templateName')"
          @keydown.enter.prevent="saveTemplate"
        />
        <button type="button" class="btn sm" :disabled="!templateName.trim() || busy" @click="saveTemplate">
          {{ t('tt.hud.save') }}
        </button>
      </div>
      <small v-if="savedMsg" class="ok" role="status">{{ savedMsg }}</small>
    </section>

    <!-- how it looks -->
    <section v-if="tab === 'style'" class="dpanel">
      <div class="group">
        <span class="head">{{ t('tt.hud.theme') }}</span>
        <div class="themes">
          <button
            v-for="th in THEMES"
            :key="th"
            type="button"
            :class="['theme', th, { on: hud.theme === th }]"
            :aria-pressed="hud.theme === th"
            @click="set({ theme: th })"
          >
            <span class="thumb" :style="{ '--a': hud.accent, '--p': hud.panel }"><i /><i /><i /></span>
            <span>{{ t(`tt.hud.themes.${th}`) }}</span>
          </button>
        </div>
      </div>
      <div class="group">
        <span class="head">{{ t('tt.hud.palette') }}</span>
        <div class="palettes">
          <button
            v-for="p in PALETTES"
            :key="p.key"
            type="button"
            class="palette"
            :class="{ on: hud.accent === p.accent && hud.panel === p.panel && hud.text === p.text }"
            :title="t(`tt.hud.palettes.${p.key}`)"
            :aria-label="t(`tt.hud.palettes.${p.key}`)"
            :style="{ background: p.panel, borderColor: p.accent }"
            @click="set({ accent: p.accent, panel: p.panel, text: p.text })"
          >
            <i :style="{ background: p.accent }" />
          </button>
        </div>
        <div class="colors">
          <label v-for="c in ['accent', 'panel', 'text'] as const" :key="c" class="color">
            <input type="color" :value="hud[c]" @input="set({ [c]: said($event) })" />
            <span>{{ t(`tt.hud.color.${c}`) }}</span>
          </label>
        </div>
      </div>
      <div class="group">
        <span class="head">{{ say('playerColors') }}</span>
        <div class="colors">
          <label v-for="side in [0, 1] as const" :key="side" class="color">
            <input type="color" :value="hud.colors[side]" @input="setColor(side, said($event))" />
            <span>{{ player(side) }}</span>
          </label>
        </div>
      </div>
      <div class="group">
        <span class="head">{{ t('tt.hud.trailColor') }}</span>
        <label class="check">
          <input
            type="checkbox"
            :checked="!hud.ball_color"
            @change="set({ ball_color: checked($event) ? '' : '#ffffff' })"
          />
          {{ say('trailByPlayer') }}
        </label>
        <label v-if="hud.ball_color" class="color">
          <input type="color" :value="hud.ball_color" @input="set({ ball_color: said($event) })" />
          <span>{{ t('tt.hud.color.ball') }}</span>
        </label>
      </div>
      <label
        v-for="[k, from, to] in [['opacity', 0.2, 1] as const, ['scale', 0.6, 1.6] as const]"
        :key="k"
        class="group"
      >
        <span class="head">
          {{ t(`tt.hud.${k}`) }} <small>{{ pct(hud[k]) }}</small>
        </span>
        <input
          type="range"
          :min="from"
          :max="to"
          step="0.05"
          :value="hud[k]"
          @input="set({ [k]: Number(said($event)) })"
        />
      </label>
    </section>

    <!-- what is shown, and where -->
    <section v-if="tab === 'elements'" class="dpanel">
      <div
        v-for="g in kit.groups"
        :key="g.master"
        class="block"
        :class="{ off: !hud[g.master] }"
        @change="scene = g.scene"
      >
        <label class="check">
          <input type="checkbox" :checked="hud[g.master]" @change="set({ [g.master]: checked($event) })" />
          <span class="what">
            <b>{{ say(`groups.${g.master}`) }}</b>
            <small>{{ say(`groupsHelp.${g.master}`) }}</small>
          </span>
        </label>
        <div v-if="g.items.length" class="subs">
          <label v-for="k in g.items" :key="k" class="check">
            <input
              type="checkbox"
              :checked="hud[k]"
              :disabled="!hud[g.master]"
              @change="set({ [k]: checked($event) })"
            />
            {{ say(`el.${k}`) }}
          </label>
        </div>
      </div>
      <h4>{{ t('tt.hud.layout') }}</h4>
      <div v-for="key in ['corner', 'landings_pos'] as const" :key="key" class="between">
        <span>{{ say(`groups.${key === 'corner' ? 'scoreboard' : 'landings'}`) }}</span>
        <div class="grid2">
          <button
            v-for="c in CORNERS"
            :key="c"
            type="button"
            :class="{ on: hud[key] === c }"
            :title="t(`tt.hud.corner.${c}`)"
            :aria-label="t(`tt.hud.corner.${c}`)"
            :aria-pressed="hud[key] === c"
            @click="set({ [key]: c })"
          />
        </div>
      </div>
      <div class="between">
        <span>{{ t('tt.hud.groups.strip') }}</span>
        <div class="seg sm" role="group" :aria-label="t('tt.hud.groups.strip')">
          <button
            v-for="p in ['top', 'bottom'] as const"
            :key="p"
            type="button"
            :class="{ on: hud.strip_pos === p }"
            :aria-pressed="hud.strip_pos === p"
            @click="set({ strip_pos: p })"
          >
            {{ t(`tt.hud.edge.${p}`) }}
          </button>
        </div>
      </div>
      <div v-if="hud.tags_pos" class="between">
        <span>{{ say('groups.tags') }}</span>
        <div class="seg sm" role="group" :aria-label="say('groups.tags')">
          <button
            v-for="p in ['below', 'above'] as const"
            :key="p"
            type="button"
            :class="{ on: hud.tags_pos === p }"
            :aria-pressed="hud.tags_pos === p"
            @click="set({ tags_pos: p })"
          >
            {{ say(`tagsPos.${p}`) }}
          </button>
        </div>
      </div>
    </section>

    <!-- the club -->
    <section v-if="tab === 'club'" class="dpanel">
      <small>{{ t(store.logo ? 'tt.hud.clubHelp' : 'tt.hud.clubNameHelp') }}</small>
      <label class="group">
        <span class="head">{{ t('tt.hud.clubName') }}</span>
        <input
          type="text"
          maxlength="40"
          :value="hud.club_name"
          :placeholder="say('clubNamePh')"
          @input="set({ club_name: said($event) })"
        />
      </label>
      <div v-if="store.logo" class="group">
        <span class="head">{{ t('tt.hud.logo') }}</span>
        <div class="logo-row">
          <span class="logo-box">
            <img v-if="hud.logo" :src="store.logo.url(hud.logo)" :alt="t('tt.hud.logo')" />
            <small v-else>{{ t('tt.hud.noLogo') }}</small>
          </span>
          <button type="button" class="btn sm" :disabled="busy" @click="logoInput?.click()">
            {{ t(hud.logo ? 'tt.hud.changeLogo' : 'tt.hud.addLogo') }}
          </button>
          <button v-if="hud.logo" type="button" class="btn sm ghost" @click="set({ logo: '' })">
            {{ t('tt.hud.removeLogo') }}
          </button>
          <input ref="logoInput" type="file" accept="image/png,image/jpeg,image/webp" hidden @change="onLogo" />
        </div>
        <small>{{ t('tt.hud.logoHelp') }}</small>
      </div>
      <div class="between">
        <span>{{ t('tt.hud.clubPos') }}</span>
        <div class="grid2">
          <button
            v-for="c in CORNERS"
            :key="c"
            type="button"
            :class="{ on: hud.logo_pos === c }"
            :title="t(`tt.hud.corner.${c}`)"
            :aria-label="t(`tt.hud.corner.${c}`)"
            :aria-pressed="hud.logo_pos === c"
            @click="set({ logo_pos: c })"
          />
        </div>
      </div>
      <small>{{ t('tt.hud.clubSave') }}</small>
      <button type="button" class="btn sm" @click="tab = 'models'">{{ t('tt.hud.toTemplates') }}</button>
    </section>
    <p v-if="error" class="error-box" role="alert">{{ error }}</p>
  </div>
</template>

<style scoped>
.designer,
.dpanel,
.group {
  display: grid;
  gap: 12px;
  min-width: 0;
}
.group {
  gap: 6px;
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
h4 {
  margin: 6px 0 0;
  font-size: 14px;
}
.head {
  font-size: 13px;
  font-weight: 600;
  color: var(--text);
}
.between {
  display: flex;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  font-size: 14px;
}
.preset {
  display: grid;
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
.preset:hover,
.preset.on,
.theme.on {
  border-color: var(--accent);
}
.preset.on,
.theme.on {
  box-shadow: inset 0 0 0 1px var(--accent);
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
  grid-template-columns: 28px minmax(0, 1fr) auto auto;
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
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 8px;
}
.designer small.ok {
  color: var(--accent-2);
}
.themes {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}
.theme {
  display: grid;
  justify-items: center;
  gap: 6px;
  padding: 8px 4px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--text);
  font: inherit;
  font-size: 13px;
  cursor: pointer;
}
/* a small drawing of each theme */
.thumb {
  display: flex;
  gap: 3px;
  padding: 6px;
  border-radius: 3px;
  background: linear-gradient(135deg, #23568f, #16304d);
}
.thumb i {
  width: 18px;
  height: 14px;
  background: var(--p);
  opacity: 0.9;
}
.theme.esport .thumb i {
  box-shadow: inset 2px 2px 0 var(--a);
}
.theme.broadcast .thumb i {
  border-radius: 3px;
  border-top: 2px solid var(--a);
}
.theme.minimal .thumb i {
  opacity: 0.55;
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
.colors,
.subs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.color {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  font-size: 13px;
  cursor: pointer;
}
.color span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.block {
  border-bottom: 1px solid var(--line);
  padding-bottom: 8px;
}
.block.off .subs {
  opacity: 0.45;
}
.what {
  display: grid;
}
.subs {
  gap: 0 8px;
  padding-left: 26px;
  font-size: 13px;
}
.grid2 {
  display: grid;
  grid-template-columns: repeat(2, 30px);
  gap: 3px;
  padding: 3px;
  border: 1px solid var(--line);
  border-radius: 4px;
}
.grid2 button {
  height: 18px;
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
  gap: 8px;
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
}
.logo-box img {
  max-width: 64px;
  max-height: 48px;
}
</style>
