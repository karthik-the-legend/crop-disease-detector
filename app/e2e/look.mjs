// Pictures of every screen with believable content.   node e2e/look.mjs [lang] [width] [light|dark]
import { mkdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
const here = dirname(fileURLToPath(import.meta.url)), shots = join(here, 'shots'), [, , lang = 'en', w = '390', theme = 'light'] = process.argv
mkdirSync(shots, { recursive: true })
const server = await preview({ root: join(here, '..'), preview: { port: 5210, strictPort: false }, logLevel: 'error' }), url = server.resolvedUrls.local[0]
const b = await chromium.launch({ channel: 'msedge' }), ctx = await b.newContext({ viewport: { width: +w, height: +w > 800 ? 860 : +w < 380 ? 740 : 844 }, serviceWorkers: 'block' }), page = await ctx.newPage()
page.on('pageerror', (e) => console.log('ERROR', e.message))
const pic = (n) => 'data:image/webp;base64,' + readFileSync(join(here, '..', 'public', 'ref', `${n}.webp`)).toString('base64')
await page.addInitScript(([l, t]) => { if (!sessionStorage.x) { if (l) localStorage.setItem('lang', l); localStorage.setItem('theme', t) } }, [lang, theme])
const pad = (n) => String(n).padStart(2, '0'), time = Array.from({ length: 72 }, (_, i) => `2026-07-0${1 + Math.floor(i / 24)}T${pad(i % 24)}:00`)
await page.route('**://api.open-meteo.com/**', (r) => r.fulfill({ json: { current: { time: '2026-07-01T06:20', wind_speed_10m: 6.4, temperature_2m: 29 }, hourly: { time, precipitation: time.map((_, i) => i === 8 ? 2 : 0), precipitation_probability: time.map(() => 20), wind_speed_10m: time.map((_, i) => i === 9 || i === 15 ? 15 : 4) } } }))
await page.goto(url); const cam = Array.from({ length: 64 }, (_, i) => i === 28 ? 1 : i % 8 > 2 && i % 8 < 6 ? .4 : .05)
const N = { bl: 'Cotton___Bacterial_blight', ok: 'Cotton___healthy', cu: 'Cotton___Leaf_curl_virus', eb: 'Tomato___Early_blight' }
await page.evaluate(([cam, rows]) => new Promise((done) => { const o = indexedDB.open('crop-checks'); o.onupgradeneeded = () => o.result.createObjectStore('checks'); o.onsuccess = () => { const t = o.result.transaction('checks', 'readwrite'), s = t.objectStore('checks')
  rows.forEach(([id, top, photo, days, status], i) => s.put({ id, at: Date.now() - days * 864e5 - i, crop: top.split('___')[0], status, ranked: [{ id: top, p: .9 }, { id: 'Cotton___Leaf_curl_virus', p: .09 }], cam, photo, done: i ? [] : ['removeLeaves'] }, id)); t.oncomplete = done } }),
[cam, [['a', N.bl, pic(N.bl), 0, 'sure'], ['b', N.ok, pic(N.ok), 1, 'sure'], ['c', N.ok, pic(N.ok), 2, 'sure'], ['d', N.bl, pic(N.bl), 4, 'likely'], ['e', N.ok, pic(N.ok), 5, 'sure'], ['f', N.eb, pic(N.eb), 6, 'sure']]])
await page.reload()
const only = process.argv[5]?.split(',')
for (const [n, h, wait, full] of [['home', '', 2300], ['check', 'check', 1900], ['result', 'result/a', 2600, 1], ['plant', 'plant/d', 2900], ['plan', 'plan', 2000, 1], ['history', 'history', 2200, 1], ['weather', 'weather', 2200], ['guide', 'guide', 1700], ['disease', 'guide/' + N.bl, 2200, 1], ['settings', 'settings', 1500]]) {
  if (only && !only.includes(n)) continue
  await page.evaluate((h) => { location.hash = '/' + h }, h); if (n === 'weather') { await page.evaluate(() => localStorage.setItem('place', '{"name":"Guntur, Andhra Pradesh","lat":16.3,"lon":80.5}')); await page.reload() }
  await page.waitForTimeout(wait); const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth); if (over > 0) console.log('WIDE', n, over)
  await page.screenshot({ path: join(shots, `n-${n}-${lang}-${w}-${theme}.png`), fullPage: !!full })
}
if (!only || only.includes('hello')) { await page.evaluate(() => { sessionStorage.x = 1; localStorage.removeItem('lang'); location.hash = '/' }); await page.reload(); await page.waitForTimeout(1700); await page.screenshot({ path: join(shots, `n-welcome-${lang}-${w}-${theme}.png`) }); await page.locator(`.langs [lang=${lang}]`).click(); await page.waitForTimeout(2600); await page.screenshot({ path: join(shots, `n-hello-${lang}-${w}-${theme}.png`) }) }
await b.close(); server.httpServer.close(); process.exit(0)
