<script setup lang="ts">
// The fields that describe a match, the same on the "new match" page and in a match's settings: the two teams
// (name and colour), the court, the net's height, the level of play.
import { useI18n } from 'vue-i18n'
import { TEAMS } from '../lib/api'
import { LEVELS, NET_MAX, NET_MIN, NETS, netOk, type MatchForm, type NetChoice } from '../lib/form'
import { number } from '../lib/format'

const form = defineModel<MatchForm>({ required: true })
const { t } = useI18n()
const NET_CHOICES: NetChoice[] = ['men', 'women', 'mixed', 'custom']
</script>

<template>
  <div class="stack big">
    <div class="two">
      <fieldset v-for="team in TEAMS" :key="team">
        <legend>
          <i class="dot" :style="{ background: form.teams[team].color }"></i>
          {{ t('volleyball.team', { id: team }) }}
        </legend>
        <small>{{ t(`volleyball.form.end.${team}`) }}</small>
        <div class="row name">
          <input
            v-model="form.teams[team].name"
            maxlength="40"
            :placeholder="t('volleyball.form.teamName')"
            :aria-label="t('volleyball.form.teamName')"
          />
          <input
            v-model="form.teams[team].color"
            type="color"
            :title="t('volleyball.form.colour')"
            :aria-label="t('volleyball.form.colour')"
          />
        </div>
      </fieldset>
    </div>

    <div class="two">
      <div class="field-like">
        <span>{{ t('volleyball.form.court') }}</span>
        <div class="seg">
          <button type="button" :class="{ on: form.kind === 'indoor' }" @click="form.kind = 'indoor'">
            {{ t('volleyball.form.indoor') }}
          </button>
          <button type="button" :class="{ on: form.kind === 'beach' }" @click="form.kind = 'beach'">
            {{ t('volleyball.form.beach') }}
          </button>
        </div>
        <small>{{ t(`volleyball.form.${form.kind}Help`) }}</small>
      </div>
      <label class="field">
        {{ t('volleyball.form.level') }} {{ t('volleyball.optional') }}
        <select v-model="form.level">
          <option value="">{{ t('volleyball.form.noLevel') }}</option>
          <option v-for="l in LEVELS" :key="l" :value="l">{{ t(`volleyball.level.${l}`) }}</option>
        </select>
      </label>
    </div>

    <div class="field-like">
      <span>{{ t('volleyball.form.net') }}</span>
      <div class="row">
        <div class="seg">
          <button v-for="n in NET_CHOICES" :key="n" type="button" :class="{ on: form.net === n }" @click="form.net = n">
            {{ t(`volleyball.form.nets.${n}`) }}<template v-if="n !== 'custom'"> · {{ number(NETS[n], 2) }} m</template>
          </button>
        </div>
        <input
          v-if="form.net === 'custom'"
          v-model.number="form.netHeight"
          class="height"
          type="number"
          step="0.01"
          :min="NET_MIN"
          :max="NET_MAX"
          placeholder="2.24"
          :aria-label="t('volleyball.form.netHeight')"
        />
      </div>
      <small v-if="!netOk(form)" class="bad">{{
        t('volleyball.form.netRange', { min: number(NET_MIN, 2), max: number(NET_MAX, 2) })
      }}</small>
      <small v-else>{{ t('volleyball.form.netHelp') }}</small>
    </div>
  </div>
</template>

<style scoped>
.name {
  flex-wrap: nowrap;
}
.field-like {
  display: grid;
  gap: 6px;
  justify-items: start;
  min-width: 0;
}
.field-like > span {
  font-size: 13px;
  color: var(--muted);
  font-weight: 600;
}
.seg {
  flex-wrap: wrap;
  max-width: 100%;
}
.height {
  width: 110px;
}
.bad {
  color: var(--danger);
}
legend {
  display: flex;
  align-items: center;
  gap: 8px;
}
</style>
