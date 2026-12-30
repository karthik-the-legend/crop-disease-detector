// The model must answer exactly as before a redesign: every example photo goes through the built app's own screens.
//   node e2e/model.mjs save     write e2e/data/model.json (done once, on the 3.1 build)
//   node e2e/model.mjs          compare the current build with it      MODEL_DIST=folder uses another build
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
const root = fileURLToPath(new URL('../', import.meta.url)), out = `${root}e2e/data/model.json`, save = process.argv[2] === 'save'
const meta = JSON.parse(readFileSync(`${root}public/model/meta.json`, 'utf8')), name = (id) => `${id.replace(/[^A-Za-z_]/g, '')}.webp`
const have = new Set(readdirSync(`${root}public/ref`)), ids = meta.classes.filter((c) => have.has(name(c)) && !/^(Soybean|Blueberry|Raspberry)/.test(c))
const server = await preview({ root, build: { outDir: process.env.MODEL_DIST ?? 'dist' }, preview: { port: 5230, strictPort: false }, logLevel: 'error' }), url = server.resolvedUrls.local[0]
const b = await chromium.launch({ channel: 'msedge' }), got = save && existsSync(out) ? JSON.parse(readFileSync(out, 'utf8')) : {}, t0 = Date.now()
async function lane(list) {
  const ctx = await b.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce', serviceWorkers: 'block' }), page = await ctx.newPage()
  await page.addInitScript(() => localStorage.setItem('lang', 'en')); await page.goto(url)
  for (const id of list) {
    if (got[id]) continue
    if (save) writeFileSync(out, JSON.stringify(got))
    await page.evaluate(() => { location.hash = '/' }); await page.locator('.home').waitFor(); await page.evaluate(() => { location.hash = '/check' })
    await page.locator(`.crop[data-crop="${id.split('___')[0]}"]`).click()
    await page.getByTestId('gallery').setInputFiles(`${root}public/ref/${name(id)}`); await page.locator('.frame canvas').waitFor(); await page.locator('.fit .go').click()
    await page.locator('.result, .alert').first().waitFor({ timeout: 60000 })
    if (await page.locator('.fit .alert').count()) { got[id] = (await page.locator('.fit .alert p').innerText()).trim(); await page.evaluate(() => { location.hash = '/' }); continue }
    got[id] = await page.evaluate(() => new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { const r = o.result.transaction('checks').objectStore('checks').getAll(); r.onsuccess = () => { const c = r.result.sort((a, b) => b.at - a.at)[0]; ok({ status: c.status, mass: c.mass, ranked: c.ranked, cam: c.cam }) } } }))
  }
  await ctx.close()
}
await Promise.all([0, 1].map((k) => lane(ids.filter((_, i) => i % 2 === k)))); await b.close(); server.httpServer.close()
if (save) { writeFileSync(out, JSON.stringify(got)); console.log('saved', Object.keys(got).length, Math.round((Date.now() - t0) / 1000), 's'); process.exit(0) }
const want = JSON.parse(readFileSync(out, 'utf8')); let bad = 0, gap = 0
for (const id of Object.keys(want)) {
  const w = want[id], g = got[id], same = typeof w === 'string' ? w === g : g && g.status === w.status && g.ranked.length === w.ranked.length && g.ranked.every((r, i) => { gap = Math.max(gap, Math.abs(r.p - w.ranked[i].p)); return r.id === w.ranked[i].id && Math.abs(r.p - w.ranked[i].p) < 1e-4 }) && g.cam.every((v, i) => Math.abs(v - w.cam[i]) <= .011)
  if (!same) { bad++; console.log('DIFFERENT', id, JSON.stringify(g)?.slice(0, 160)) }
}
console.log(bad ? 'FAIL' : 'PASS', `model answers unchanged: ${Object.keys(want).length - bad}/${Object.keys(want).length}, largest score gap ${gap.toExponential(1)}`); process.exit(bad ? 1 : 0)
