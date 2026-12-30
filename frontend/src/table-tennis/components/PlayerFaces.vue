<script setup lang="ts">
// The two players as they stand at the start, end 1 then end 2, each with the name to write under them. Which side (A or
// B) is at which end follows from it: nobody has to know what a side is.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, clock, type PlayersSeen } from '../lib/api'
import type { FacesState } from '../lib/faces'
import type { MatchForm } from '../lib/form'

const props = defineProps<{
  id: string
  state: FacesState
  seen: PlayersSeen | null
  turning: boolean
  width: number
  height: number
}>()
const form = defineModel<MatchForm>({ required: true })
const emit = defineEmits<{ next: []; without: [] }>()
const { t } = useI18n()

const ready = computed(() => props.state === 'found' && !!props.seen)
/** the side at end 1, then the one at end 2 */
const sides = computed(() => (form.value.end === 'B' ? [1, 0] : [0, 1]))
const swap = () => (form.value.end = form.value.end === 'B' ? 'A' : 'B')
const said = computed(() => {
  if (props.state === 'waiting') return t('tt.faces.waiting')
  if (!ready.value) return t('tt.faces.searching')
  const asked = t(props.seen!.clear ? 'tt.faces.found' : 'tt.faces.unsure')
  return props.turning ? `${asked} ${t('tt.faces.turning')}` : asked
})
</script>

<template>
  <div class="stack">
    <p role="status" class="said">{{ said }}</p>
    <div class="faces" :class="{ ready }">
      <label v-for="(side, k) in sides" :key="k" class="field">
        <span class="face">
          <svg v-if="seen" :viewBox="seen.players[k].box.join(' ')" aria-hidden="true">
            <image :href="api.frameUrl(id, seen.players[k].t)" :width="width" :height="height" />
          </svg>
          <b
            >{{ t('tt.setup.side', { n: k + 1 }) }}<template v-if="seen"> · {{ clock(seen.players[k].t) }}</template></b
          >
        </span>
        <span class="named"><i class="key" :class="`s${side}`"></i>{{ t(`tt.setup.name${'AB'[side]}`) }}</span>
        <input v-model="form.names[side]" maxlength="40" />
      </label>
    </div>
    <div class="row">
      <button type="button" class="btn sm" :disabled="!ready" @click="swap">{{ t('tt.faces.swap') }}</button>
      <button type="button" class="btn sm" :disabled="!ready" @click="emit('next')">{{ t('tt.faces.next') }}</button>
      <button type="button" class="btn sm ghost" @click="emit('without')">{{ t('tt.faces.without') }}</button>
    </div>
  </div>
</template>

<style scoped>
/* room for two lines whatever is said: nothing below moves when the players are found */
.said {
  font-size: 14px;
  min-height: 3em;
}
.faces {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
.face {
  position: relative;
  display: block;
  aspect-ratio: 4 / 5;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: #0b1520;
  overflow: hidden;
}
.face svg {
  display: block;
  width: 100%;
  height: 100%;
  opacity: 0.35;
}
.ready .face svg {
  opacity: 1;
}
.face b {
  position: absolute;
  left: 6px;
  bottom: 6px;
  padding: 2px 8px;
  border-radius: 6px;
  background: rgba(8, 16, 24, 0.8);
  color: var(--text);
  font-size: 12px;
}
</style>
