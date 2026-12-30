<script setup lang="ts">
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { HudOptions } from '../lib/api'

defineProps<{ image: string; names: string[] }>()
const hud = defineModel<HudOptions>({ required: true })
const { locale } = useI18n()
const fr = computed(() => locale.value === 'fr')
const flags = ['scoreboard', 'trail', 'bounces', 'shots'] as const
const corners = ['TL', 'TR', 'BL', 'BR'] as const
const key = 'nitomatch.padel.huds.v1'
const title = ref('')
const error = ref(false)
const presets = ref<Record<string, HudOptions>>({})
try {
  presets.value = JSON.parse(localStorage.getItem(key) || '{}') ?? {}
} catch {
  error.value = true
}

function save(name: string, remove = false) {
  if (!name || name === '__proto__') return
  const next = { ...presets.value, [name]: { ...hud.value } }
  if (remove) delete next[name]
  try {
    localStorage.setItem(key, JSON.stringify(next))
    presets.value = next
    title.value = ''
    error.value = false
  } catch {
    error.value = true
  }
}
</script>

<template>
  <section class="designer">
    <strong>Padel · HUD</strong>
    <small>{{
      fr
        ? 'Simulation sur ton image · sélectionne un coin pour le score'
        : 'Sample on your frame · select a corner for the score'
    }}</small>
    <div class="sample" :style="{ '--ink': hud.accent }">
      <img v-if="image" :src="image" alt="" />
      <svg viewBox="0 0 320 180" aria-hidden="true">
        <path v-if="hud.trail" d="M92 68 Q139 54 188 104" fill="none" stroke="var(--ink)" stroke-width="2" />
        <ellipse v-if="hud.bounces" cx="188" cy="104" rx="8" ry="3" stroke="#61ff86" fill="none" />
        <text
          v-if="hud.shots"
          x="125"
          y="130"
          fill="white"
          stroke="#101c29"
          stroke-width="3"
          paint-order="stroke"
          font-size="10"
        >
          {{ fr ? 'Volée' : 'Volley' }} · 62 km/h
        </text>
      </svg>
      <button
        v-for="c in corners"
        :key="c"
        type="button"
        :class="c"
        :aria-label="c"
        :aria-pressed="hud.corner === c"
        @click="hud.corner = c"
      >
        <template v-if="hud.scoreboard && hud.corner === c">
          <span v-for="i in [0, 1]" :key="i"
            ><b>{{ names[i] || (i ? 'B' : 'A') }}</b
            >{{ i ? '2   15' : '3   30' }}</span
          >
        </template>
        <template v-else>＋</template>
      </button>
    </div>
    <div class="tools">
      <input v-model="hud.accent" type="color" :aria-label="fr ? 'Couleur' : 'Colour'" />
      <label v-for="(k, i) in flags" :key="k"
        ><input v-model="hud[k]" type="checkbox" />{{
          (fr ? ['Score', 'Trace', 'Rebonds', 'Coups'] : ['Score', 'Trail', 'Bounces', 'Shots'])[i]
        }}</label
      >
    </div>
    <div class="tools">
      <input
        v-model.trim="title"
        maxlength="36"
        :placeholder="fr ? 'Nom du modèle' : 'Preset name'"
        @keydown.enter.prevent="save(title)"
      />
      <button type="button" class="btn sm" :disabled="!title" @click="save(title)">
        {{ fr ? 'Enregistrer ici' : 'Save locally' }}
      </button>
    </div>
    <div v-for="(preset, name) in presets" :key="name" class="tools">
      <button type="button" class="btn sm" @click="hud = { ...preset }">{{ name }}</button>
      <button type="button" class="btn sm" @click="save(String(name), true)">{{ fr ? 'Supprimer' : 'Delete' }}</button>
    </div>
    <small v-if="error">{{ fr ? 'Stockage du navigateur indisponible' : 'Browser storage unavailable' }}</small>
  </section>
</template>

<style scoped>
.designer {
  display: grid;
  gap: 0.75rem;
  margin-block: 1rem;
  min-width: 0;
}
.tools,
.tools label {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  align-items: center;
  font-size: 0.86rem;
}
.tools input[type='color'] {
  width: 42px;
  padding: 2px;
}
.sample {
  position: relative;
  aspect-ratio: 16/9;
  background: #153545;
  border-radius: 12px;
  overflow: hidden;
  max-width: 650px;
  width: 100%;
}
.sample img,
.sample svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.sample button {
  position: absolute;
  color: white;
  background: #081628d9;
  border: 1px dashed #ffffff94;
  padding: 5px 9px;
  border-radius: 5px;
  cursor: pointer;
}
.sample button[aria-pressed='true'] {
  border: 0;
  border-left: 4px solid var(--ink);
}
.sample span {
  display: flex;
  gap: 10px;
  justify-content: space-between;
  white-space: pre;
  font: 600 11px/1.6 system-ui;
}
.sample b {
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 98px;
}
.TL,
.TR {
  top: 5%;
}
.BL,
.BR {
  bottom: 5%;
}
.TL,
.BL {
  left: 3%;
}
.TR,
.BR {
  right: 3%;
}
</style>
