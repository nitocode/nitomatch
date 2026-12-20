<script setup lang="ts">
// What leaves the computer: the results as a file (match.json, the open NitoMatch format), the match's bundle
// (the results with what the analysis keeps, to open it again elsewhere), a table of the rallies for a
// spreadsheet, and the videos made.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, ralliesOf, type MatchInfo, type Render } from '../lib/api'
import { madeAt, megabytes, playerName, teamName, teamsOf } from '../lib/format'
import { useResults } from '../lib/results'

const props = defineProps<{ match: string; info: MatchInfo; arg?: string }>()
const { t } = useI18n()
const doc = useResults().doc
const analysed = computed(() => props.info.status === 'analysed')
const renders = ref<Render[]>([])
const error = ref('')
onMounted(async () => {
  try {
    renders.value = await api.renders(props.match)
  } catch (e) {
    error.value = (e as Error).message
  }
})
const to = (tab: string) => ({ name: 'volleyball-match', params: { id: props.match, tab } })
const base = computed(() => props.info.name.replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '') || props.match)

/** the rallies, one per line, as a spreadsheet opens them */
function ralliesCsv() {
  const results = doc.value
  if (!results) return
  const teams = teamsOf(results)
  const cell = (v: unknown) => {
    const text = v == null ? '' : String(v)
    return /[";\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
  }
  const head = ['rally', 'set', 'start_s', 'end_s', 'duration_s', 'serving', 'server', 'winner', 'reason', 'by']
  const lines = [[...head, 'score_A', 'score_B', 'touches', 'crossings', 'checked'].join(';')]
  for (const r of ralliesOf(results)) {
    if (r.ignored) continue
    lines.push(
      [
        r.id,
        r.set,
        r.t.toFixed(2),
        r.end_t.toFixed(2),
        r.duration_s.toFixed(2),
        r.serving ? teamName(teams, r.serving) : '',
        r.server ? playerName(results, r.server) : '',
        r.winner ? teamName(teams, r.winner) : '',
        r.reason,
        r.by ? playerName(results, r.by) : '',
        r.score_after?.A,
        r.score_after?.B,
        r.touches,
        r.crossings,
        r.reviewed || r.source === 'user' ? 1 : 0,
      ]
        .map(cell)
        .join(';'),
    )
  }
  // the mark at the start tells a spreadsheet the accents are UTF-8
  const blob = new Blob(['﻿' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `${base.value}-rallies.csv`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
</script>

<template>
  <div class="stack big">
    <p v-if="error" class="error-box">{{ error }}</p>
    <p v-if="!analysed" class="notice warn">
      {{ t('volleyball.needAnalysis') }}
      <RouterLink :to="to('analysis')">{{ t('volleyball.toAnalysis') }} →</RouterLink>
    </p>

    <div class="cards">
      <section class="panel">
        <h2>{{ t('volleyball.export.results') }}</h2>
        <p class="muted">{{ t('volleyball.export.resultsHelp') }}</p>
        <a
          class="btn"
          :class="{ off: !analysed }"
          :href="analysed ? api.fileUrl(match, 'match.json') : undefined"
          :download="`${base}.match.json`"
        >
          ⬇ match.json
        </a>
      </section>
      <section class="panel">
        <h2>{{ t('volleyball.export.table') }}</h2>
        <p class="muted">{{ t('volleyball.export.tableHelp') }}</p>
        <button class="btn" type="button" :disabled="!doc" @click="ralliesCsv">
          ⬇ {{ t('volleyball.export.tableFile') }}
        </button>
      </section>
      <section class="panel">
        <h2>{{ t('volleyball.export.bundle') }}</h2>
        <p class="muted">{{ t('volleyball.export.bundleHelp') }}</p>
        <a class="btn" :class="{ off: !analysed }" :href="analysed ? api.bundleUrl(match) : undefined" download>
          ⬇ {{ t('volleyball.export.bundleFile') }}
        </a>
      </section>
    </div>

    <section class="panel">
      <header>
        <div class="stack tight">
          <h2>{{ t('volleyball.export.videos') }}</h2>
          <small>{{ t('volleyball.export.videosHelp') }}</small>
        </div>
        <RouterLink class="btn sm" :to="to('video')">{{ t('volleyball.export.makeVideo') }} →</RouterLink>
      </header>
      <p v-if="!renders.length" class="muted">{{ t('volleyball.video.none') }}</p>
      <div v-else class="table-wrap">
        <table>
          <tbody>
            <tr v-for="r in renders" :key="r.name">
              <td>
                <b>{{ r.name }}</b>
              </td>
              <td>{{ madeAt(r.made) }}</td>
              <td class="num">{{ megabytes(r.size_mb) }}</td>
              <td class="num">
                <a class="btn sm" :href="r.url" :download="r.name">⬇ {{ t('volleyball.download') }}</a>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.panel .btn {
  justify-self: start;
}
.btn.off {
  opacity: 0.45;
  pointer-events: none;
}
</style>
