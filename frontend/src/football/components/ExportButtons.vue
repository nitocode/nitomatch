<script setup lang="ts">
// "Download" saves a PNG; "Share" opens the phone's share sheet when the browser allows it, and downloads the
// image otherwise.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { download, shareOrDownload } from '../../lib/exporting'

const props = withDefaults(defineProps<{ make: () => Promise<Blob>; filename: string; title?: string }>(), {
  title: 'NitoMatch',
})
const { t } = useI18n()
const busy = ref(false)
const said = ref('')

async function run(share: boolean) {
  busy.value = true
  said.value = ''
  try {
    const blob = await props.make()
    if (share) {
      const how = await shareOrDownload(blob, props.filename, props.title)
      if (how === 'downloaded') said.value = t('football.export.downloadedInstead')
    } else {
      download(blob, props.filename)
    }
  } catch (e) {
    said.value = t('football.export.failed', { msg: (e as Error).message })
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="row export">
    <button class="btn sm" :disabled="busy" @click="run(false)">⬇ {{ t('football.export.download') }}</button>
    <button class="btn sm" :disabled="busy" @click="run(true)">↗ {{ t('football.export.share') }}</button>
    <small v-if="said">{{ said }}</small>
  </div>
</template>
