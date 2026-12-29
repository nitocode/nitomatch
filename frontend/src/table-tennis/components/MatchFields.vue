<script setup lang="ts">
// Who plays, at which end, the format and the score at the start: the same fields before the launch and on the
// analysed match.
import { useI18n } from 'vue-i18n'
import { LEVELS } from '../lib/api'
import type { MatchForm } from '../lib/form'

defineProps<{ part?: 'players' | 'score' }>()
const form = defineModel<MatchForm>({ required: true })
const { t } = useI18n()
</script>

<template>
  <fieldset v-if="part !== 'score'">
    <legend>{{ t('tt.setup.players') }}</legend>
    <!-- `players`: another way to say who plays and at which end (PlayerFaces.vue) -->
    <slot name="players" />
    <div class="two">
      <label v-for="(s, k) in $slots.players ? [] : (['A', 'B'] as const)" :key="s" class="field">
        <span class="named"><i class="key" :class="`s${k}`"></i>{{ t(`tt.setup.name${s}`) }}</span>
        <input v-model="form.names[k]" maxlength="40" />
      </label>
      <label v-for="s in ['A', 'B'] as const" :key="`h${s}`" class="field">
        {{ t(`tt.setup.hand${s}`) }}
        <select v-model="form.hands[s]">
          <option value="">{{ t('tt.setup.handAuto') }}</option>
          <option value="right">{{ t('tt.setup.right') }}</option>
          <option value="left">{{ t('tt.setup.left') }}</option>
        </select>
      </label>
    </div>
    <template v-if="!$slots.players">
      <label class="field">
        {{ t('tt.setup.end') }}
        <select v-model="form.end">
          <option value="">{{ t('tt.setup.endAuto') }}</option>
          <option value="A">{{ form.names[0] || 'A' }}</option>
          <option value="B">{{ form.names[1] || 'B' }}</option>
        </select>
      </label>
      <small>{{ t('tt.setup.endHelp') }}</small>
      <slot name="end" />
    </template>
    <label class="field">
      {{ t('tt.setup.level') }}
      <select v-model="form.level">
        <option v-for="l in LEVELS" :key="l" :value="l">{{ t(`tt.levels.${l}`) }}</option>
      </select>
    </label>
  </fieldset>
  <fieldset v-if="part !== 'players'">
    <legend>{{ t('tt.setup.score') }}</legend>
    <div class="two">
      <label class="field">
        {{ t('tt.setup.format') }}
        <select v-model.number="form.toWin">
          <option v-for="n in [1, 2, 3, 4]" :key="n" :value="n">{{ t('tt.setup.best', { n }, n) }}</option>
        </select>
      </label>
      <label class="field">
        {{ t('tt.setup.gameTo') }}
        <select v-model.number="form.to">
          <option :value="11">{{ t('tt.setup.to11') }}</option>
          <option :value="21">{{ t('tt.setup.to21') }}</option>
        </select>
      </label>
    </div>
    <small>{{ t('tt.setup.scoreHelp') }}</small>
    <table class="start">
      <thead>
        <tr>
          <th></th>
          <th>{{ t('tt.setup.games') }}</th>
          <th>{{ t('tt.setup.points') }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="k in [0, 1]" :key="k">
          <th scope="row">
            <span class="named"><i class="key" :class="`s${k}`"></i>{{ form.names[k] || ['A', 'B'][k] }}</span>
          </th>
          <td>
            <input
              v-model.number="form.games[k]"
              type="number"
              min="0"
              :max="form.toWin - 1"
              :aria-label="t('tt.setup.games')"
            />
          </td>
          <td>
            <input v-model.number="form.points[k]" type="number" min="0" max="40" :aria-label="t('tt.setup.points')" />
          </td>
        </tr>
      </tbody>
    </table>
    <label class="field">
      {{ t('tt.setup.server') }}
      <select v-model="form.server">
        <option value="">{{ t('tt.setup.serverAuto') }}</option>
        <option value="A">{{ form.names[0] || 'A' }}</option>
        <option value="B">{{ form.names[1] || 'B' }}</option>
      </select>
    </label>
  </fieldset>
</template>

<style scoped>
.start input {
  width: 72px !important;
}
.start td,
.start th {
  border: 0;
  padding: 4px 6px;
}
</style>
