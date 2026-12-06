<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import { REPO_URL, VERSION, VERSION_LABEL } from '../lib/site'

const { t } = useI18n()
const year = new Date().getFullYear()
const repo = (path: string) => `${REPO_URL}/blob/main/${path}`
</script>

<template>
  <footer class="foot">
    <div class="foot-inner">
      <div class="about">
        <div class="line">
          <b>NitoMatch</b>
          <a :href="repo('CHANGELOG.md')" target="_blank" rel="noopener" class="ver" :title="VERSION">{{
            VERSION_LABEL
          }}</a>
        </div>
        <p class="small muted">{{ t('footer.tagline') }}</p>
        <p class="small muted">© {{ year }} NitoMatch · {{ t('landing.license') }} · {{ t('landing.credits') }}</p>
      </div>
      <nav class="links small" :aria-label="t('footer.nav')">
        <RouterLink to="/demo">{{ t('nav.demo') }}</RouterLink>
        <RouterLink to="/docs">{{ t('nav.docs') }}</RouterLink>
        <a :href="repo('ROADMAP.md')" target="_blank" rel="noopener">{{ t('footer.roadmap') }}</a>
        <a :href="repo('CHANGELOG.md')" target="_blank" rel="noopener">{{ t('footer.changelog') }}</a>
        <a :href="repo('CONTRIBUTING.md')" target="_blank" rel="noopener">{{ t('landing.ctaContribute') }}</a>
        <a :href="repo('TRADEMARKS.md')" target="_blank" rel="noopener">{{ t('footer.trademark') }}</a>
        <RouterLink to="/legal">{{ t('footer.legal') }}</RouterLink>
        <a :href="REPO_URL" target="_blank" rel="noopener">GitHub</a>
      </nav>
    </div>
  </footer>
</template>

<style scoped>
.foot {
  border-top: 1px solid var(--line);
  margin-top: 40px;
}
.foot-inner {
  max-width: 1280px;
  margin: 0 auto;
  padding: 24px 16px 36px;
  display: flex;
  flex-wrap: wrap;
  gap: 18px 40px;
  justify-content: space-between;
}
.about {
  min-width: 0;
}
.line {
  display: flex;
  align-items: center;
  gap: 10px;
}
.ver {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.06em;
  padding: 1px 7px;
  border-radius: 99px;
  border: 1px solid rgba(79, 216, 255, 0.4);
  color: var(--accent);
}
.about p {
  margin: 6px 0 0;
}
.links {
  display: flex;
  flex-wrap: wrap;
  align-content: flex-start;
  gap: 8px 18px;
  max-width: 560px;
}
.links a {
  color: var(--muted);
  font-weight: 600;
}
.links a:hover {
  color: var(--text);
}
</style>
