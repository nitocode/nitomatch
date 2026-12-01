import { copyFileSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig, type Plugin } from 'vite'
import vue from '@vitejs/plugin-vue'

// shown on the website (footer, hero); bump it in package.json when releasing
const { version } = JSON.parse(readFileSync(resolve('package.json'), 'utf8')) as { version: string }

// `npm run build:site` builds the public website (landing, demo, docs; no backend) into
// dist-site/, e.g. for GitHub Pages with SITE_BASE=/<repo>/. `npm run build:preview` builds
// the same website without the install guide and the links to the repository (landing and
// demo only), for a host that publishes from a private repository (Cloudflare, wrangler.jsonc).
/**
 * The pages of the website that have an address of their own ("docs" for /docs), read from
 * the router: one word, no parameter.
 */
function sitePages(): string[] {
  const router = readFileSync(resolve('src/router.ts'), 'utf8')
  const pages = [...router.matchAll(/(?:path|alias): ['"]\/([a-z0-9-]+)['"]/g)].map((m) => m[1])
  if (!pages.length) throw new Error('no page found in src/router.ts: has the way routes are written changed?')
  return [...new Set(pages)]
}

export default defineConfig(({ mode }) => {
  const site = mode === 'site' || mode === 'preview'
  const spaFallback: Plugin = {
    name: 'spa-pages',
    apply: 'build',
    closeBundle() {
      if (mode !== 'site') return
      // GitHub Pages serves 404.html for unknown paths: let the router handle them.
      // Cloudflare is told to do it in wrangler.jsonc (and Cloudflare Pages does it by itself,
      // as long as there is no 404.html).
      // It answers those paths with the status 404 though: the page shows, but search engines
      // and link previews see an error. GitHub Pages also serves docs.html at /docs, so a copy
      // of index.html named after each page makes a direct link to it answer 200.
      for (const name of ['404', ...sitePages()]) {
        copyFileSync(resolve('dist-site/index.html'), resolve(`dist-site/${name}.html`))
      }
    },
  }
  return {
    base: site ? (process.env.SITE_BASE ?? '/') : '/',
    define: { __APP_VERSION__: JSON.stringify(version) },
    plugins: [vue(), spaFallback],
    // three.js (3D replay) is a lazy chunk of ~600 kB, loaded only when the replay opens
    build: { outDir: site ? 'dist-site' : 'dist', chunkSizeWarningLimit: 800 },
    server: {
      port: 5173,
      proxy: {
        '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
      },
    },
  }
})
