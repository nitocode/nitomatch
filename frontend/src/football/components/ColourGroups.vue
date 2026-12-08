<script setup lang="ts">
// The colours each camera sees, group by group (step `teams`), with a few pictures: when the teams are badly
// split (a fluo bib the camera sees grey, a shirt split in light and shade...), the owner says which team each
// colour is, or that it is nobody's (public, referee, next pitch). Saved as the camera's colours in the match
// file, then the teams and identities are recomputed.
import { computed, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type Job } from '../lib/api'

interface Group {
  group: string
  hex: string
  pictures: string[]
  minutes: number
  /** the team the analysis put this colour with */
  team: string
  role: string
}
interface CameraColours {
  camera: string
  groups: Group[]
  /** what the owner already said: team (or "other") -> colours */
  given: Record<string, string[]>
}

const props = defineProps<{ match: string; teams: { id: string; name: string }[]; busy?: boolean }>()
const emit = defineEmits<{ started: [job: Job] }>()
const { t } = useI18n()
const open = ref(false)
const cameras = ref<CameraColours[] | null>(null)
/** camera -> {group: team id, "other" or "" (the analysis decides)} */
const chosen = reactive<Record<string, Record<string, string>>>({})
const error = ref('')
const saving = ref('')

const teamName = (id: string) =>
  id === 'other' ? t('football.colourGroups.nobody') : props.teams.find((x) => x.id === id)?.name || id
async function load() {
  error.value = ''
  try {
    cameras.value = (await api.colours(props.match)) as CameraColours[]
    for (const c of cameras.value) {
      // a group of a team the owner already gave colours for: that team; the rest: the analysis decides
      chosen[c.camera] = Object.fromEntries(
        c.groups.map((g) => [
          g.group,
          g.role === 'outsider' && c.given.other ? 'other' : c.given[g.team] && g.role === 'player' ? g.team : '',
        ]),
      )
    }
  } catch (e) {
    error.value = (e as Error).message
  }
}
function toggle() {
  open.value = !open.value
  if (open.value && !cameras.value) load()
}
const changed = (c: CameraColours) => c.groups.some((g) => (chosen[c.camera][g.group] || '') !== '')
const what = computed(() => (cameras.value || []).filter((c) => c.groups.length))
async function save(c: CameraColours) {
  saving.value = c.camera
  error.value = ''
  try {
    const job = await api.saveColours(props.match, c.camera, chosen[c.camera])
    emit('started', job)
    open.value = false
    cameras.value = null
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = ''
  }
}
</script>

<template>
  <section class="panel">
    <header>
      <div class="stack">
        <h2>{{ t('football.colourGroups.title') }}</h2>
        <small>{{ t('football.colourGroups.help') }}</small>
      </div>
      <button class="btn ghost sm" @click="toggle">
        {{ open ? t('football.fold') : t('football.colourGroups.show') }}
      </button>
    </header>
    <template v-if="open">
      <p v-if="error" class="error-box">{{ error }}</p>
      <p v-if="!cameras" class="muted">{{ t('football.loading') }}</p>
      <p v-else-if="!what.length" class="notice">{{ t('football.colourGroups.none') }}</p>
      <div v-for="c in what" :key="c.camera" class="stack">
        <b v-if="what.length > 1">{{ c.camera }}</b>
        <div v-for="g in c.groups" :key="g.group" class="group">
          <span class="swatch" :style="{ background: g.hex }" :title="g.hex"></span>
          <div class="thumbs small-thumbs">
            <img v-for="src in g.pictures.slice(0, 5)" :key="src" :src="src" loading="lazy" alt="" />
          </div>
          <div class="stack tight choice">
            <small
              >{{ t('football.colourGroups.seen', { min: g.minutes }) }} <b>{{ teamName(g.team) }}</b></small
            >
            <select
              v-model="chosen[c.camera][g.group]"
              :aria-label="t('football.colourGroups.teamOf', { group: g.group })"
            >
              <option value="">{{ t('football.colourGroups.auto') }}</option>
              <option v-for="x in teams" :key="x.id" :value="x.id">{{ x.name }}</option>
              <option value="other">{{ t('football.colourGroups.other') }}</option>
            </select>
          </div>
        </div>
        <div class="row">
          <button class="btn primary" :disabled="busy || saving === c.camera || !changed(c)" @click="save(c)">
            {{ saving === c.camera ? t('football.saving') : t('football.colourGroups.save') }}
          </button>
          <small class="muted">{{ t('football.colourGroups.after') }}</small>
        </div>
      </div>
    </template>
  </section>
</template>

<style scoped>
.tight {
  gap: 4px;
}
.group {
  display: grid;
  grid-template-columns: 28px minmax(0, 1fr) minmax(200px, 260px);
  gap: 10px;
  align-items: center;
  padding: 8px 0;
  border-bottom: 1px solid var(--line);
}
.swatch {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  border: 1px solid var(--line);
}
.small-thumbs img {
  height: 72px;
}
@media (max-width: 760px) {
  .group {
    grid-template-columns: 28px minmax(0, 1fr);
  }
  .choice {
    grid-column: 1 / -1;
  }
}
</style>
