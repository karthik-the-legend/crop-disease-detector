// End-to-end check of the built app in a real browser (Edge or Chrome).
//   npm run build && npm run e2e            screenshots land in e2e/shots
import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'

const here = dirname(fileURLToPath(import.meta.url)), shots = join(here, 'shots')
mkdirSync(shots, { recursive: true })
const only = process.argv[2]
const leaf = (n) => join(here, '..', 'public', 'ref', n)
const server = await preview({ root: join(here, '..'), preview: { port: 5199, strictPort: false }, logLevel: 'error' })
const url = server.resolvedUrls.local[0]
const browser = await chromium.launch({ channel: process.env.E2E_CHANNEL ?? 'msedge' })
let failed = 0
const ok = (name, cond, extra = '') => { console.log(cond ? 'PASS' : 'FAIL', name, extra); if (!cond) failed++ }

async function open(size, lang = 'en') {
  const ctx = await browser.newContext({ viewport: size, deviceScaleFactor: 1, hasTouch: size.width < 800, serviceWorkers: 'allow' })
  const page = await ctx.newPage()
  page.on('pageerror', (e) => ok('no page error', false, e.message))
  page.on('console', (m) => m.type() === 'error' && !/ERR_|Failed to load resource/.test(m.text()) && ok('no console error', false, m.text()))
  await page.addInitScript((l) => { if (l) localStorage.setItem('lang', l) }, lang)
  await page.goto(url)
  return { ctx, page }
}
const fits = (page) => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)
const shot = (page, n, full = false) => page.screenshot({ path: join(shots, `${n}.png`), fullPage: full })
const crop = (page, i) => page.locator('.crop').nth(i).click()

async function checkLeaf(page, file) {
  await page.getByTestId('gallery').setInputFiles(file)
  await page.locator('.frame canvas').waitFor()
  await page.locator('.fit .go').click()
  await page.locator('.result').waitFor({ timeout: 60000 })
}

const tests = {
  async phone() {
    const { ctx, page } = await open({ width: 375, height: 760 }, null)
    await shot(page, '1-welcome')
    await page.locator('.langs button').first().click()
    await page.locator('.crops').waitFor()
    ok('take photo is off until a crop is chosen', await page.locator('.dock .go').isDisabled())
    await crop(page, 2)
    ok('and on afterwards', await page.locator('.dock .go').isEnabled())
    ok('home fits', await fits(page)); await shot(page, '2-home')
    await page.getByTestId('gallery').setInputFiles(leaf('Tomato___Early_blight.webp'))
    await page.locator('.frame canvas').waitFor()
    await page.locator('.zoom input').fill('1.6')
    ok('crop screen fits', await fits(page)); await shot(page, '3-fit')
    const t = Date.now()
    await page.locator('.fit .go').click()
    await page.locator('.result').waitFor({ timeout: 60000 })
    console.log('     check took', Date.now() - t, 'ms:', await page.locator('.say h1').innerText())
    ok('result fits', await fits(page)); await shot(page, '4-result', true)
    const step = page.locator('.steps label').first()
    if (await step.count()) {
      await step.click(); await page.reload(); await page.locator('.result').waitFor()
      ok('ticked step survives a reload', await page.locator('.steps input').first().isChecked())
      if (await page.locator('.look .text').count()) { await page.locator('.look .text').click(); await shot(page, '5-heat') }
    }
    await page.locator('.say > .go').click(); await page.locator('.crops').waitFor()
    await checkLeaf(page, leaf('Tomato___healthy.webp'))
    ok('second check links to the first', await page.locator('.then').count() === 1); await shot(page, '6-follow', true)
    await page.locator('.tabs a').nth(1).click(); await page.locator('.history li').first().waitFor()
    ok('history lists both', await page.locator('.history li').count() === 2); await shot(page, '7-history')
    await page.locator('.history .icon').first().click(); await page.locator('.toast button').click()
    await page.waitForTimeout(300)
    ok('undo restores a deleted check', await page.locator('.history li').count() === 2)
    await ctx.close()
  },
  async bad() {
    const { ctx, page } = await open({ width: 375, height: 760 })
    await crop(page, 2)
    const png = (await page.evaluate(() => { const c = document.createElement('canvas'); c.width = c.height = 300; c.getContext('2d').fillRect(0, 0, 300, 300); return c.toDataURL().split(',')[1] }))
    await page.getByTestId('gallery').setInputFiles({ name: 'dark.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') })
    await page.locator('.fit .go').click(); await page.locator('.alert').waitFor()
    ok('dark photo is refused', /dark/.test(await page.locator('.alert').innerText())); await shot(page, '8-dark')
    await page.locator('.bar .icon').click()
    await page.getByTestId('gallery').setInputFiles({ name: 'x.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not a photo') })
    await page.locator('.alert').waitFor()
    ok('broken file is explained', /could not be opened/.test(await page.locator('.alert').innerText()))
    await ctx.close()
  },
  async many() {
    const { ctx, page } = await open({ width: 375, height: 760 })
    await crop(page, 2)
    await page.getByTestId('many').setInputFiles(['Late_blight', 'Early_blight', 'healthy', 'Leaf_Mold'].map((n) => leaf(`Tomato___${n}.webp`)))
    await page.locator('.many .note').waitFor({ timeout: 60000 })
    ok('all four photos are counted', (await page.locator('.tally b').allInnerTexts()).reduce((a, t) => a + +t.split('/')[0], 0) === 4)
    ok('many fits', await fits(page)); await shot(page, '9-many', true)
    await ctx.close()
  },
  async languages() {
    for (const lang of ['hi', 'te', 'ta', 'kn']) {
      const { ctx, page } = await open({ width: 360, height: 740 }, lang)
      await page.locator('.crops').waitFor(); await crop(page, 0)
      ok(`${lang} home fits`, await fits(page)); await shot(page, `lang-${lang}-home`)
      await page.goto(`${url}#/guide/${encodeURIComponent('Rice___Blast')}`); await page.locator('.steps').first().waitFor()
      ok(`${lang} disease page fits`, await fits(page)); await shot(page, `lang-${lang}-disease`, true)
      await ctx.close()
    }
  },
  async desktop() {
    const { ctx, page } = await open({ width: 1280, height: 820 })
    await page.locator('.crops').waitFor(); await crop(page, 2); await shot(page, 'desk-home')
    await checkLeaf(page, leaf('Tomato___Late_blight.webp')); await shot(page, 'desk-result')
    await page.goto(`${url}#/guide`); await page.locator('.guide li').first().waitFor(); await page.waitForTimeout(400); await shot(page, 'desk-guide')
    ok('no missing pictures', await page.evaluate(async () => { const i = [...document.images]; i.forEach((x) => { x.loading = 'eager' }); await Promise.all(i.map((x) => x.decode().catch(() => {}))); return i.every((x) => x.naturalWidth) }))
    await page.goto(`${url}#/settings`); await page.locator('.acc').waitFor(); await shot(page, 'desk-settings')
    await ctx.close()
  },
  async offline() {
    const { ctx, page } = await open({ width: 375, height: 760 })
    await page.evaluate(() => navigator.serviceWorker.ready)
    await page.waitForFunction(() => navigator.serviceWorker.controller, null, { timeout: 60000 })
    await ctx.setOffline(true); await page.reload(); await page.locator('.crops').waitFor()
    await crop(page, 2); await checkLeaf(page, leaf('Tomato___Late_blight.webp'))
    ok('a check works with no network after one visit', true)
    ok('online-only advice is hidden', await page.locator('.online').count() === 0)
    await ctx.close()
  },
  /** Held-out field photos through the real app must match Python (training/parity.py writes them). */
  async parity() {
    const dir = process.env.PARITY_DIR ?? join(here, '..', '..', '..', 'field-data', 'cache', 'parity')
    if (!existsSync(join(dir, 'want.json'))) return console.log('SKIP parity: run training/parity.py first')
    const want = JSON.parse(readFileSync(join(dir, 'want.json'), 'utf8'))
    const { ctx, page } = await open({ width: 375, height: 760 })
    let same = 0, right = 0, seen = 0, gap = 0
    for (const w of want) {
      await page.goto(`${url}#/`)
      await page.locator(`.crop[data-crop="${w.crop}"]`).click()
      await page.getByTestId('gallery').setInputFiles(join(dir, w.file))
      await page.locator('.frame canvas').waitFor()
      await page.locator('.fit .go').click()
      await page.locator('.result, .alert').first().waitFor({ timeout: 60000 })
      if (await page.locator('.alert').count()) { await page.locator('.bar .icon').click(); continue }
      const got = await page.evaluate(() => new Promise((ok) => {
        const o = indexedDB.open('crop-checks')
        o.onsuccess = () => { const r = o.result.transaction('checks').objectStore('checks').getAll(); r.onsuccess = () => ok(r.result.sort((a, b) => b.at - a.at)[0].ranked[0]) }
      }))
      seen++; same += got.id === w.top; right += got.id === w.truth; gap = Math.max(gap, Math.abs(got.p - w.p))
      if (got.id !== w.top) console.log('     differs', w.file, got, w.top, w.p)
      await page.locator('.say > .go').click(); await page.locator('.crops').waitFor()
    }
    ok('app agrees with Python on field photos', same / seen >= 0.95 && seen >= want.length * 0.85, `${same}/${seen} same, ${right}/${seen} correct, ${want.length - seen} refused for quality, largest score gap ${gap.toFixed(2)}`)
    await ctx.close()
  },
}
try { for (const [n, f] of Object.entries(tests)) if (!only || only.split(',').includes(n)) { console.log(`-- ${n}`); try { await f() } catch (e) { ok(n, false, e.message.split('\n')[0]) } } }
finally { await browser.close(); await server.close?.(); server.httpServer.close() }
console.log(failed ? `${failed} failed` : 'all passed'); process.exit(failed ? 1 : 0)
