<script setup lang="ts">
// The players as they stand at the start, the camera's end first, each end with the name to write under it: who plays
// on the camera's side follows from it. Looked for once the court is placed; nothing found, or a user who would rather
// not, and the page asks in words (`shown` says which). Tennis and padel: two players an end in doubles.
import { computed, onBeforeUnmount, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useFaces } from '../../table-tennis/lib/faces'
import type { PlayerSearch } from '../../table-tennis/lib/api'
import { clock, racketApi, type Side } from '../lib/api'

const props = defineProps<{
  id: string
  padel: boolean
  /** where to look, or null while the court is not placed */
  at: Omit<PlayerSearch, 'refused' | 'found_t'> | null
  width: number
  height: number
  /** said while the court is not placed, in the sport's own words */
  waiting?: string
}>()
/** left out by a page that writes the names itself, in the `name` slot */
const nameA = defineModel<string>('nameA', { default: '' })
const nameB = defineModel<string>('nameB', { default: '' })
const near = defineModel<'' | Side>('near', { required: true })
/** the names are written here: the page has no need to ask for them */
const shown = defineModel<boolean>('shown', { required: true })
/** the time of the picture they were found in: the two of an end are named in the order they stand there */
const foundT = defineModel<number | null>('foundT', { default: null })
const { t } = useI18n()
const api = racketApi(props.padel)

let nearFromFaces = false
const faces = useFaces(
  () => props.id,
  () => {
    if (near.value) return
    near.value = 'A' // the first name goes under the first face
    nearFromFaces = true
  },
  api.findPlayers,
)
const { state, seen, turning } = faces
const inWords = computed(() => state.value === 'none' || state.value === 'off')
watch(
  inWords,
  (on) => {
    shown.value = !on
    if (on && nearFromFaces) near.value = ''
    nearFromFaces = false
    if (on) foundT.value = null
  },
  { immediate: true },
)
watch(
  () => seen.value?.t,
  (at) => at !== undefined && (foundT.value = at),
)
const where = computed(() => (props.at ? JSON.stringify(props.at) : ''))
let soon: number | undefined
watch(
  where,
  (now) => {
    clearTimeout(soon)
    if (!now) faces.wait()
    else soon = window.setTimeout(() => faces.start(JSON.parse(now)), 500) // a corner being dragged, a time typed
  },
  { immediate: true },
)
onBeforeUnmount(() => {
  clearTimeout(soon)
  faces.stop()
})

const ready = computed(() => state.value === 'found' && !!seen.value)
/** the side at the camera's end, then the one at the other */
const sides = computed<Side[]>(() => (near.value === 'B' ? ['B', 'A'] : ['A', 'B']))
const swap = () => (near.value = near.value === 'B' ? 'A' : 'B')
const nameOf = (side: Side) => (side === 'A' ? nameA.value : nameB.value)
function write(side: Side, ev: Event) {
  const said = (ev.target as HTMLInputElement).value
  if (side === 'A') nameA.value = said
  else nameB.value = said
}
const facesAt = (end: number) => (seen.value?.players ?? []).filter((p) => p.end === end)
const said = computed(() => {
  if (state.value === 'waiting') return props.waiting ?? t('tennis.faces.waiting')
  if (!ready.value) return t('tennis.faces.searching')
  const asked = t(seen.value!.clear ? 'tennis.faces.found' : 'tennis.faces.unsure')
  return turning.value ? `${asked} ${t('tennis.faces.turning')}` : asked
})
</script>

<template>
  <div v-if="!inWords" class="stack">
    <p role="status" class="said">{{ said }}</p>
    <div class="faces" :class="{ ready }">
      <div v-for="(side, end) in sides" :key="end" class="end">
        <span class="face">
          <svg
            v-for="(face, k) in facesAt(end)"
            :key="k"
            :viewBox="face.box.join(' ')"
            preserveAspectRatio="xMidYMid slice"
            aria-hidden="true"
          >
            <image :href="api.frameUrl(id, face.t)" :width="width" :height="height" />
          </svg>
          <b
            >{{ t(end === 0 ? 'tennis.faces.near' : 'tennis.faces.far')
            }}<template v-if="facesAt(end).length === 1"> · {{ clock(facesAt(end)[0].t) }}</template></b
          >
        </span>
        <slot name="name" :side="side" :end="end">
          <label class="field">
            {{ t(side === 'A' ? 'tennis.setup.nameA' : 'tennis.setup.nameB') }}
            <input :value="nameOf(side)" maxlength="40" @input="write(side, $event)" />
          </label>
        </slot>
      </div>
    </div>
    <div class="row">
      <button type="button" class="btn sm" :disabled="!ready" @click="swap">{{ t('tennis.faces.swap') }}</button>
      <button type="button" class="btn sm" :disabled="!ready" @click="faces.next()">
        {{ t('tennis.faces.next') }}
      </button>
      <button type="button" class="btn sm ghost" @click="faces.without()">{{ t('tennis.faces.without') }}</button>
    </div>
  </div>
  <div v-else class="row">
    <button type="button" class="btn sm ghost" :disabled="!at" @click="faces.again()">
      {{ t('tennis.faces.again') }}
    </button>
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
.end {
  display: grid;
  align-content: start;
  gap: 8px;
}
.face {
  position: relative;
  display: flex;
  gap: 2px;
  aspect-ratio: 4 / 5;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: #0b1520;
  overflow: hidden;
}
.face svg {
  flex: 1;
  min-width: 0;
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
