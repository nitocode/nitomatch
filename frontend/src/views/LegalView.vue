<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { LEGAL, LEGAL_UPDATED } from '../content/legal'
import { internalLinks, md } from '../lib/md'

const { t, locale } = useI18n()
const router = useRouter()
const lang = computed(() => (locale.value === 'fr' ? 'fr' : 'en'))
const sections = computed(() => LEGAL[lang.value])
const updated = computed(() =>
  new Date(`${LEGAL_UPDATED}T12:00:00`).toLocaleDateString(lang.value, {
    day: 'numeric',
    month: 'long',
    year: 'numeric',
  }),
)
const onClick = internalLinks(router)
</script>

<template>
  <main class="container legal">
    <header class="head">
      <span class="kicker">{{ t('legal.kicker') }}</span>
      <h1>{{ t('legal.title') }}</h1>
      <p class="small muted">{{ t('legal.updated', { date: updated }) }}</p>
    </header>
    <article class="content" @click="onClick">
      <section v-for="s in sections" :id="s.id" :key="s.id" class="sec">
        <h2>{{ s.title }}</h2>
        <template v-for="(b, k) in s.blocks" :key="k">
          <p v-if="'p' in b" v-html="md(b.p)" />
          <ul v-else-if="'list' in b">
            <li v-for="(it, j) in b.list" :key="j" v-html="md(it)" />
          </ul>
        </template>
      </section>
    </article>
  </main>
</template>

<style scoped>
.head {
  max-width: 760px;
  margin: 8px 0 24px;
}
.head h1 {
  font-size: clamp(28px, 4vw, 40px);
  margin: 6px 0 8px;
}
.head p {
  margin: 0;
}
.content {
  max-width: 760px;
}
.sec {
  padding-bottom: 22px;
  margin-bottom: 22px;
  border-bottom: 1px solid var(--line);
  scroll-margin-top: 76px;
}
.sec:last-child {
  border-bottom: 0;
}
h2 {
  font-size: 22px;
  margin-bottom: 12px;
}
p,
li {
  color: #c4d2df;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
ul {
  padding-left: 20px;
  display: grid;
  gap: 8px;
}
</style>
