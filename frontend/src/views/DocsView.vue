<script setup lang="ts">
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { DOCS } from '../content/docs'
import { internalLinks, md } from '../lib/md'
import { REPO_URL } from '../lib/site'

const { t, locale } = useI18n()
const router = useRouter()
const sections = computed(() => DOCS[(locale.value as 'fr' | 'en') ?? 'en'] ?? DOCS.en)
const copied = ref('')
const onClick = internalLinks(router)
// a block of commands line by line, each line cut at its spaces: a command longer than the box goes on to the
// next line between two words, never inside one (an option like --accept-source-agreements stays whole)
const codeLines = (code: string) => code.split('\n').map((line) => line.split(/(\s+)/))
async function copy(code: string, key: string) {
  try {
    await navigator.clipboard.writeText(code)
    copied.value = key
    setTimeout(() => (copied.value = ''), 1500)
  } catch {
    /* clipboard unavailable */
  }
}
</script>

<template>
  <main class="container docs">
    <header class="head">
      <span class="kicker">{{ t('docs.kicker') }}</span>
      <h1>{{ t('docs.title') }}</h1>
      <p class="muted">{{ t('docs.lead') }}</p>
    </header>
    <div class="layout">
      <nav class="toc" :aria-label="t('docs.toc')">
        <div class="small muted label">{{ t('docs.toc') }}</div>
        <a v-for="s in sections" :key="s.id" :href="`#${s.id}`" @click.prevent="router.push({ hash: `#${s.id}` })">{{
          s.title
        }}</a>
        <a class="small edit" :href="`${REPO_URL}/blob/main/docs/install.md`" target="_blank" rel="noopener"
          >{{ t('docs.edit') }} ↗</a
        >
      </nav>
      <article class="content" @click="onClick">
        <section v-for="s in sections" :id="s.id" :key="s.id" class="sec">
          <h2>{{ s.title }}</h2>
          <template v-for="(b, k) in s.blocks" :key="k">
            <p v-if="'p' in b" v-html="md(b.p)" />
            <ul v-else-if="'list' in b">
              <li v-for="(it, j) in b.list" :key="j" v-html="md(it)" />
            </ul>
            <div v-else-if="'code' in b" class="code">
              <!-- kept on one line: inside <pre>, a line break of the template would be shown -->
              <pre><code><span v-for="(line, j) in codeLines(b.code)" :key="j" class="line"><template v-for="(part, i) in line" :key="i"><span v-if="part.trim()" class="word">{{ part }}</span><template v-else>{{ part }}</template></template></span></code></pre>
              <button class="btn sm ghost copy" @click="copy(b.code, `${s.id}-${k}`)">
                {{ copied === `${s.id}-${k}` ? t('docs.copied') : t('docs.copy') }}
              </button>
            </div>
            <p v-else-if="'note' in b" class="note" :class="b.tone ?? 'info'" v-html="md(b.note)" />
            <div v-else-if="'table' in b" class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th v-for="(c, j) in b.table[0]" :key="j" v-html="md(c)" />
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="(row, i) in b.table.slice(1)" :key="i">
                    <td v-for="(c, j) in row" :key="j" v-html="md(c)" />
                  </tr>
                </tbody>
              </table>
            </div>
          </template>
        </section>
      </article>
    </div>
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
.layout {
  display: grid;
  grid-template-columns: 220px minmax(0, 1fr);
  gap: 40px;
  align-items: start;
}
.toc {
  position: sticky;
  top: 76px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  border-left: 1px solid var(--line);
  padding-left: 14px;
}
.toc a {
  color: var(--muted);
  font-size: 14px;
}
.toc a:hover {
  color: var(--text);
}
.label {
  text-transform: uppercase;
  letter-spacing: 0.1em;
  font-size: 12px;
}
.edit {
  margin-top: 8px;
}
.content {
  max-width: 820px;
  min-width: 0;
}
.sec {
  padding-bottom: 28px;
  margin-bottom: 28px;
  border-bottom: 1px solid var(--line);
  scroll-margin-top: 76px;
}
.sec:last-child {
  border-bottom: 0;
}
h2 {
  font-size: 24px;
  margin-bottom: 14px;
}
p,
li {
  color: #c4d2df;
  line-height: 1.6;
}
ul {
  padding-left: 20px;
  display: grid;
  gap: 6px;
}
.content :deep(code) {
  font-family: ui-monospace, 'Cascadia Code', Consolas, monospace;
  font-size: 0.9em;
  background: #0b1520;
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 1px 5px;
}
.code {
  position: relative;
  margin: 12px 0;
}
.code pre {
  margin: 0;
  padding: 14px 16px;
  padding-right: 80px;
  border-radius: var(--radius);
  background: #060c12;
  border: 1px solid var(--line);
  overflow-x: auto;
  line-height: 1.6;
  /* a command longer than the box goes on to the next line: it is read whole, without scrolling */
  white-space: pre-wrap;
}
.code pre code {
  display: block;
  border: 0;
  background: none;
  padding: 0;
  color: #cfe3f2;
}
.code .line {
  display: block;
  min-height: 1.6em;
  /* the rest of a long command is set in: it does not read as a new command */
  padding-left: 2ch;
  text-indent: -2ch;
}
.code .word {
  display: inline-block;
  max-width: 100%;
  text-indent: 0;
  /* only a word wider than the box by itself (a long address on a phone) is cut */
  overflow-wrap: anywhere;
}
.copy {
  position: absolute;
  top: 8px;
  right: 8px;
}
.note {
  padding: 10px 14px;
  border-radius: var(--radius);
  border: 1px solid rgba(79, 216, 255, 0.35);
  background: rgba(79, 216, 255, 0.06);
}
.note.warn {
  border-color: rgba(255, 181, 71, 0.4);
  background: rgba(255, 181, 71, 0.06);
}
.table-wrap {
  overflow-x: auto;
  margin: 12px 0;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 14px;
}
th,
td {
  text-align: left;
  padding: 8px 12px;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
th {
  color: var(--text);
  background: var(--panel-2);
}
td {
  color: #c4d2df;
}
@media (max-width: 860px) {
  .layout {
    grid-template-columns: 1fr;
    gap: 16px;
  }
  .toc {
    position: static;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 8px 14px;
    border-left: 0;
    padding-left: 0;
  }
  .label,
  .edit {
    width: 100%;
  }
}
</style>
