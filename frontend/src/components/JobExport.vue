<script setup lang="ts">
// What leaves the app from a badminton analysis: its data in NitoMatch's public format (match.json: the same
// envelope as the other sports), the same data as spreadsheet tables, the HUD video, and the analysis as one
// file for another computer (its preparation, its results, or everything).
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, type Job, type MatchFile } from '../lib/api'
import { download } from '../lib/exporting'
import { zip } from '../lib/zip'

const props = defineProps<{ job: Job }>()
const { t, locale } = useI18n()
const busy = ref(false)
const error = ref('')
const KINDS = ['setup', 'results', 'analysis'] as const

type Cell = string | number | boolean | number[] | null | undefined
/** a table for the spreadsheet of the interface's language: French = semicolons and decimal commas */
function csv(rows: Cell[][]): string {
  const french = locale.value === 'fr'
  const cell = (v: Cell) => {
    if (v == null) return ''
    if (Array.isArray(v)) return v.join('-')
    const text = typeof v === 'number' ? (french ? String(v).replace('.', ',') : String(v)) : String(v)
    return /[;,"\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
  }
  return '﻿' + rows.map((r) => r.map(cell).join(french ? ';' : ',')).join('\r\n') + '\r\n'
}
const columns = (rows: Record<string, Cell>[], first: string[]) => [
  ...first,
  ...[...new Set(rows.flatMap((r) => Object.keys(r)))].filter((k) => !first.includes(k)),
]

/** players, rallies and shots as three tables, from match.json: every field it has is a column */
async function tables() {
  busy.value = true
  error.value = ''
  try {
    const doc: MatchFile = await api.matchFile(props.job.id)
    const stats = [...new Set(doc.players.flatMap((p) => Object.keys(p.stats)))]
    const players = csv([
      ['id', 'name', 'team', ...stats],
      ...doc.players.map((p) => [p.id, p.name, p.team, ...stats.map((k) => p.stats[k])]),
    ])
    const sheet = (type: string, first: string[]) => {
      const rows = doc.events.filter((e) => e.type === type).map(({ type: _type, ...rest }) => rest)
      const keys = columns(rows, first).filter((k) => rows.some((r) => r[k] != null))
      return csv([keys, ...rows.map((r) => keys.map((k) => r[k]))])
    }
    const files = [
      { name: 'players.csv', data: players },
      { name: 'rallies.csv', data: sheet('rally', ['rally', 't', 'end_t', 'team', 'reason', 'score_after']) },
      { name: 'shots.csv', data: sheet('shot', ['rally', 't', 'player', 'team', 'shot', 'speed_kmh']) },
    ]
    download(await zip(files), `nitomatch-badminton-${props.job.id}-tables.zip`)
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="export">
    <section class="panel hud">
      <h3>{{ t('dataExport.title') }}</h3>
      <p class="muted small">{{ t('dataExport.help') }}</p>
      <div class="kinds">
        <div class="kind">
          <div class="text">
            <b>{{ t('dataExport.json.label') }}</b>
            <span class="muted small">{{ t('dataExport.json.text') }}</span>
          </div>
          <a class="btn sm" :href="api.matchFileUrl(job.id)" download>⬇ {{ t('dataExport.download') }}</a>
        </div>
        <div class="kind">
          <div class="text">
            <b>{{ t('dataExport.csv.label') }}</b>
            <span class="muted small">{{ t('dataExport.csv.text') }}</span>
          </div>
          <button class="btn sm" :disabled="busy" @click="tables">⬇ {{ t('dataExport.download') }}</button>
        </div>
        <div class="kind">
          <div class="text">
            <b>{{ t('dataExport.video.label') }}</b>
            <span class="muted small">{{ t('dataExport.video.text') }}</span>
          </div>
          <a class="btn sm" :href="api.downloadUrl(job.id)">⬇ {{ t('dataExport.download') }}</a>
        </div>
      </div>
      <div v-if="error" class="error-box">{{ error }}</div>
    </section>

    <section class="panel">
      <h3>{{ t('exchange.title') }}</h3>
      <p class="muted small">{{ t('exchange.help') }}</p>
      <div class="kinds">
        <div v-for="k in KINDS" :key="k" class="kind">
          <div class="text">
            <b>{{ t(`exchange.${k}.label`) }}</b>
            <span class="muted small">{{ t(`exchange.${k}.text`) }}</span>
          </div>
          <!-- a link the browser downloads: the HUD video is in it, never held in the page -->
          <a class="btn sm" :href="api.bundleUrl(job.id, k)" download>⬇ {{ t('dataExport.download') }}</a>
        </div>
      </div>
      <p class="muted small">{{ t('exchange.video') }}</p>
    </section>
  </div>
</template>

<style scoped>
.export {
  display: grid;
  gap: 16px;
  max-width: 860px;
}
.export p {
  margin: 0;
}
.panel {
  display: grid;
  gap: 12px;
}
.kinds {
  display: grid;
  gap: 8px;
}
.kind {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
}
.text {
  display: grid;
  gap: 2px;
  min-width: 0;
}
</style>
