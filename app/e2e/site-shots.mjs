// Real app screens for the website, in every language: `npm run build && node e2e/site-shots.mjs [en,hi]`
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import sharp from 'sharp'
import { preview } from 'vite'
const at = (p) => fileURLToPath(new URL(p, import.meta.url)), out = at('../../site/img/screens/'); mkdirSync(out, { recursive: true })
const LEAF = at(`../../../field-data/cache/parity/${process.argv[3] ?? '5895'}.png`)      // a cotton photo the model never trained on (SAR-CLD-2024, CC BY 4.0)
const server = await preview({ root: at('..'), preview: { port: 5211, strictPort: false }, logLevel: 'error' }), url = server.resolvedUrls.local[0], b = await chromium.launch({ channel: 'msedge' })
for (const lang of (process.argv[2] ?? 'en,hi,te,ta,kn').split(',')) {
  const c = await b.newContext({ viewport: { width: 360, height: 720 }, deviceScaleFactor: 2, serviceWorkers: 'block' }), p = await c.newPage(); p.on('console', (m) => m.type() === 'error' && console.log(lang, m.text())); p.on('pageerror', (e) => console.log(lang, e.message))
  const shot = async (n) => { await p.evaluate(() => document.fonts.ready); await p.waitForTimeout(700)
    await sharp(await p.screenshot()).resize(600).webp({ quality: 88 }).toFile(`${out}${lang}-${n}.webp`) }
  await p.addInitScript((l) => { localStorage.setItem('lang', l); localStorage.setItem('theme', 'light') }, lang); await p.goto(`${url}#/check`)
  await p.locator('.crop[data-crop=Cotton]').click(); await p.evaluate(() => scrollTo(0, 0)); await shot(1)
  await p.getByTestId('gallery').setInputFiles(LEAF); await p.locator('.frame canvas').waitFor(); await shot(2)
  await p.locator('.fit .go').click(); await p.locator('.result').waitFor({ timeout: 60000 }).catch(async (e) => { await p.screenshot({ path: at('./shots/stuck.png') }); throw e }); await shot(3)
  if (lang === 'en') console.log((await p.locator('.verdict').innerText()).replaceAll('\n', ' / '))
  await p.locator('.steps').first().evaluate((e) => scrollTo(0, e.getBoundingClientRect().top + scrollY - 24)); await shot(4)
  await c.close()
}
await b.close(); server.httpServer.close(); process.exit(0)
