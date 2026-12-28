// End-to-end check of the built app in a real browser (Edge or Chrome).
//   npm run build && npm run e2e            screenshots land in e2e/shots
import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { AxeBuilder } from '@axe-core/playwright'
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

async function open(size, lang = 'en', at = 'check', theme = '', more = {}) {
  const ctx = await browser.newContext({ ...more, viewport: size, deviceScaleFactor: 1, hasTouch: size.width < 800, serviceWorkers: 'allow' })
  const page = await ctx.newPage()
  page.on('pageerror', (e) => ok('no page error', false, e.message))
  page.on('console', (m) => m.type() === 'error' && !/ERR_|Failed to load resource/.test(m.text()) && ok('no console error', false, m.text()))
  await page.addInitScript(([l, t]) => { if (l) localStorage.setItem('lang', l); if (t) localStorage.setItem('theme', t) }, [lang, theme])
  await page.goto(`${url}#/${at}`)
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

/** Every screen against WCAG 2.2 AA (axe-core), plus tap targets of at least 44 px. */
async function a11y(theme) {
    const { ctx, page } = await open({ width: 360, height: 740 }, 'en', 'check', theme)
    const scan = async (name) => {
      await page.waitForTimeout(2300); await shot(page, `a11y-${theme}-${(name || 'home-used').replaceAll('/', '-')}`)
      const v = (await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa', 'best-practice']).analyze()).violations
      ok(`${name}: accessibility`, !v.length, v.map((x) => `${x.id} x${x.nodes.length} ${x.nodes[0].target} ${x.nodes[0].any?.[0]?.message ?? ''}`).join(' | '))
      const small = await page.evaluate(() => [...document.querySelectorAll('button, a[href], .crop, input[type=range]')].map((e) => [e, e.getBoundingClientRect()]).filter(([, r]) => r.width && (r.height < 44 || r.width < 44)).map(([e]) => (e.innerText || e.className || e.tagName).slice(0, 30)))
      ok(`${name}: tap targets`, !small.length, small.join(' | '))
    }
    await page.locator('.crops').waitFor(); await scan('check'); await page.goto(`${url}#/`); await page.locator('.home .shots').waitFor(); await scan('home'); await page.goto(`${url}#/check`); await page.locator('.crops').waitFor()
    await crop(page, 2); await page.locator('.dock .go').click(); await page.locator('.sheet').waitFor(); await scan('tips'); await page.keyboard.press('Escape')
    await page.getByTestId('gallery').setInputFiles(leaf('Tomato___Early_blight.webp')); await page.locator('.frame canvas').waitFor(); await scan('fit')
    await page.locator('.fit .go').click(); await page.locator('.result').waitFor({ timeout: 60000 }); await scan('result')
    for (const [p, sel] of [['', '.home .history li'], ['history', '.history li'], ['weather', '#town'], ['guide', '.guide li'], ['guide/Rice___Blast', '.steps'], ['settings', '.acc'], ['plan', '.plan .steps'], ['plant/' + await page.evaluate(() => new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { o.result.transaction('checks').objectStore('checks').getAllKeys().onsuccess = (e) => ok(e.target.result[0]) } })), '.field']]) {
      await page.goto(`${url}#/${p}`); await page.locator(sel).first().waitFor(); await scan(p)
    }
    await ctx.close()
  }

const tests = {
  async phone() {
    const { ctx, page } = await open({ width: 375, height: 760 }, null)
    await shot(page, '1-welcome')
    await page.locator('.langs button').first().click(); await page.locator('.hello .cta').waitFor(); await page.waitForTimeout(1800)
    ok('hello fits', await fits(page)); await shot(page, '1-hello'); await page.locator('.hello .cta').click()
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
    console.log('     check took', Date.now() - t, 'ms:', await page.locator('.verdict-card h1').innerText())
    ok('result fits', await fits(page)); await shot(page, '4-result', true)
    const step = page.locator('.steps label').first()
    if (await step.count()) {
      await step.click(); await page.reload(); await page.locator('.result').waitFor()
      ok('ticked step survives a reload', await page.locator('.steps input').first().isChecked())
      if (await page.locator('.seen').count()) { await page.locator('.seen').click(); ok('heat picture shows', await page.locator('.heat').isVisible()); await shot(page, '5-heat') }
    }
    await page.locator('.say a[href^="#/scan/"]').click(); await page.locator('.crops').waitFor()
    await checkLeaf(page, leaf('Tomato___healthy.webp'))
    ok('second check links to the first', await page.locator('.then').count() === 1); await shot(page, '6-follow', true)
    await page.locator('.tabs a[href="#/history"]').click(); await page.locator('.history li').first().waitFor()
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
    await page.getByText('Check it anyway').click(); await page.locator('.result').waitFor({ timeout: 60000 })
    ok('a refused photo can still be checked, never as a strong match', !/Strong match/.test(await page.locator('.result').innerText()))
    await page.goto(`${url}#/check`); await page.locator('.crops').waitFor()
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
      ok(`${lang} check fits`, await fits(page)); await shot(page, `lang-${lang}-check`)
      await page.goto(`${url}#/`); await page.locator('.home .shots').waitFor(); await page.waitForTimeout(250)
      ok(`${lang} home fits`, await fits(page) && await page.evaluate(() => [...document.querySelectorAll('.tabs [aria-current] span')].every((e) => e.scrollWidth <= e.parentElement.clientWidth + 1))); await shot(page, `lang-${lang}-home`)
      await page.goto(`${url}#/weather`); await page.locator('#town').waitFor(); ok(`${lang} weather fits`, await fits(page)); await shot(page, `lang-${lang}-weather`)
      await page.goto(`${url}#/guide/${encodeURIComponent('Rice___Blast')}`); await page.locator('.steps').first().waitFor()
      ok(`${lang} disease page fits`, await fits(page)); await shot(page, `lang-${lang}-disease`, true)
      await ctx.close()
    }
  },
  async desktop() {
    const { ctx, page } = await open({ width: 1280, height: 820 })
    await page.locator('.crops').waitFor(); await crop(page, 2); await shot(page, 'desk-check'); await page.goto(`${url}#/`); await page.locator('.start').waitFor(); await page.waitForTimeout(2200); await shot(page, 'desk-home'); await page.goto(`${url}#/check`); await page.locator('.crops').waitFor()
    await checkLeaf(page, leaf('Tomato___Late_blight.webp')); await page.waitForTimeout(2600); await shot(page, 'desk-result')
    await page.goto(`${url}#/guide`); await page.locator('.guide li').first().waitFor(); await page.waitForTimeout(400); await shot(page, 'desk-guide'); await page.locator('.chips button').nth(1).click(); ok('guide can show one crop', await page.locator('.guide > section').count() === 1); await page.locator('.chips button').first().click()
    ok('no missing pictures', await page.evaluate(async () => { const i = [...document.images]; i.forEach((x) => { x.loading = 'eager' }); await Promise.all(i.map((x) => x.decode().catch(() => {}))); return i.every((x) => x.naturalWidth) }))
    await page.goto(`${url}#/settings`); await page.locator('.acc').waitFor(); await shot(page, 'desk-settings')
    await ctx.close()
  },
  async leaves() {
    const { ctx, page } = await open({ width: 360, height: 740 })
    await crop(page, 2); await shot(page, 'home-tips', true)
    await page.locator('.dock .go').click(); await page.locator('.sheet').waitFor(); await page.waitForTimeout(200); await shot(page, 'sheet')
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.locator('.sheet .go').click()])
    ok('photo tips come first, then the camera', !!chooser)
    const [again] = await Promise.all([page.waitForEvent('filechooser'), page.locator('.dock .go').click()]); ok('and only once', !!again)
    await checkLeaf(page, leaf('Tomato___Septoria_leaf_spot.webp')); await shot(page, 'result-one', true)
    await page.locator('.more a').click(); await page.locator('.add').waitFor(); ok('add leaf fits', await fits(page)); await shot(page, 'add-leaf')
    await checkLeaf(page, leaf('Tomato___Septoria_leaf_spot.webp'))
    ok('two leaves are combined', /Leaves checked: 2/.test(await page.locator('.leaves').innerText())); await shot(page, 'result-two', true)
    await page.reload(); await page.locator('.leaves').waitFor(); ok('and kept after a reload', await page.locator('.leaves img').count() === 2)
    await page.goto(`${url}#/history`); await page.locator('.history li').first().waitFor()
    ok('one plant is one entry', await page.locator('.history li').count() === 1)
    await page.evaluate(() => new Promise((done) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => {
      const s = o.result.transaction('checks', 'readwrite').objectStore('checks'); s.openCursor().onsuccess = (e) => { const c = e.target.result; if (c) { c.update({ ...c.value, at: Date.now() - 5 * 864e5 }); c.continue() } else done() } } }))
    await page.goto(`${url}#/`); await page.locator('.island').waitFor(); ok('a sick plant is brought back after some days', true); await shot(page, 'home-again')
    await page.locator('.island').click(); await page.locator('.field .ring').waitFor(); await page.waitForTimeout(1500); ok('the reminder opens that plant', await fits(page)); await shot(page, 'plant')
    await page.locator('.tabs a[href="#/plan"]').click(); await page.locator('.plan .steps label').first().waitFor(); await page.waitForTimeout(700)
    const count = page.locator('.sum > b'), before = await count.innerText(); await page.locator('.plan .steps label').first().click(); await page.waitForTimeout(200)
    ok('ticking a step moves the count', await count.innerText() !== before, `${before} -> ${await count.innerText()}`); await page.reload(); await page.locator('.plan .steps').waitFor()
    ok('and it is remembered', await page.locator('.plan .steps input').first().isChecked()); ok('plan fits', await fits(page)); await shot(page, 'plan', true)
    await page.goto(`${url}#/check`); await page.getByText('My crop is not here').click(); ok('a missing crop leads to a real person', await page.locator('.missing .call').isVisible()); await shot(page, 'home-missing', true)
    await ctx.close()
  },
  async weather() {
    const { ctx, page } = await open({ width: 360, height: 740 })
    const pad = (n) => String(n).padStart(2, '0'), time = Array.from({ length: 72 }, (_, i) => `2026-07-0${1 + Math.floor(i / 24)}T${pad(i % 24)}:00`)
    let asked = ''
    await page.route('**://api.open-meteo.com/**', (r) => { asked = r.request().url(); return r.fulfill({ json: { current: { time: '2026-07-01T09:20' }, hourly: { time, precipitation: time.map((_, i) => i === 16 ? 2 : 0), precipitation_probability: time.map(() => 5), wind_speed_10m: time.map((_, i) => i === 9 || i === 32 ? 15 : 4) } } }) })
    await page.route('**://geocoding-api.open-meteo.com/**', (r) => r.fulfill({ json: /Nowhere/.test(r.request().url()) ? {} : { results: [{ name: 'Guntur', admin1: 'Andhra Pradesh', latitude: 16.29974, longitude: 80.45729 }] } }))
    await page.goto(`${url}#/weather`); await page.locator('#town').fill('Nowhere'); await page.keyboard.press('Enter'); await page.locator('.alert').waitFor()
    ok('an unknown town is explained', /No place/.test(await page.locator('.alert').innerText()))
    await page.locator('#town').fill('Guntur'); await page.keyboard.press('Enter'); await page.locator('.verdict').waitFor()
    ok('windy now, so wait for the next good hour', /Wait/.test(await page.locator('.verdict').innerText()), (await page.locator('.verdict').innerText()).replaceAll('\n', ' / '))
    const slide = page.locator('.slide input'), first = await page.locator('.when b').innerText(); await slide.focus(); await page.keyboard.press('ArrowRight'); await page.waitForTimeout(150)
    ok('the hour slider works by keyboard', await page.locator('.when b').innerText() !== first && /good/i.test(await slide.getAttribute('aria-valuetext')), await slide.getAttribute('aria-valuetext'))
    const box = await page.locator('.slide').boundingBox(); await page.mouse.move(box.x + 20, box.y + 30); await page.mouse.down(); await page.mouse.move(box.x + box.width * .7, box.y + 30, { steps: 6 }); await page.mouse.up()
    ok('and by dragging', +await slide.inputValue() > 5, await slide.inputValue())
    ok('only a rounded position is sent', /latitude=16\.3&longitude=80\.5&/.test(asked)); ok('weather fits', await fits(page)); await shot(page, 'weather', true)
    await page.unroute('**://api.open-meteo.com/**'); await page.route('**://api.open-meteo.com/**', (r) => r.abort()); await page.reload()
    await page.locator('.alert').waitFor({ timeout: 30000 }); ok('no internet is explained', /Could not get/.test(await page.locator('.alert').innerText()))
    await ctx.close()
  },
  a11y: () => a11y('light'),
  dark: () => a11y('dark'),
  async theme() {
    const { ctx, page } = await open({ width: 360, height: 740 }, 'en', '')
    const bg = () => page.evaluate(() => getComputedStyle(document.documentElement).backgroundColor), a = await bg()
    await page.locator('.top button.icon').click(); await page.waitForTimeout(900); const b = await bg()
    ok('dark can be chosen', a !== b, `${a} -> ${b}`); await page.reload(); await page.locator('.start').waitFor(); ok('and is remembered', await bg() === b)
    for (const t of ['check', 'history', 'plan', '', 'check', 'plan', 'history', '']) await page.locator(`.tabs a[href="#/${t}"]`).click()
    await page.waitForTimeout(1200); ok('fast taps end on the right screen', await page.locator('.home').isVisible() && await page.locator('main > section').count() === 1); await ctx.close()
    for (const l of ['en', 'hi', 'te', 'ta', 'kn']) for (const h of [640, 800]) {
      const c = await browser.newContext({ viewport: { width: 360, height: h }, serviceWorkers: 'block' }), q = await c.newPage(); await q.goto(url); await q.locator(`.langs [lang=${l}]`).click(); await q.waitForTimeout(1900)
      const gap = await q.evaluate(() => document.querySelector('.hello .cta').getBoundingClientRect().top - document.querySelector('.hello p').getBoundingClientRect().bottom)
      // The plant is drawn up to 16% taller than its place.
      const over = await q.evaluate(() => { const p = document.querySelector('.hello p').getBoundingClientRect(), t = document.querySelector('.hello .stage').getBoundingClientRect(), leaves = [...document.querySelectorAll('.hello .leaf')].map((e) => e.getBoundingClientRect())
        const words = [...document.querySelectorAll('.hello .wd, .hello p')].map((e) => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect() })
        return (document.documentElement.lang !== 'en' && p.bottom > t.top - t.height * .16) || leaves.some((a) => a.width && words.some((b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top)) })
      ok(`${l} ${h} nothing covers the hello text`, !over)
      ok(`${l} ${h} hello text clear of the button`, gap > 60 && await fits(q), Math.round(gap)); await shot(q, `hello-${l}-${h}`); await c.close()
    }
    const calm = await open({ width: 360, height: 740 }, 'en', '', '', { reducedMotion: 'reduce' }); await calm.page.locator('.tiles').waitFor(); await calm.page.waitForTimeout(150)
    ok('reduced motion: nothing runs and all is shown', await calm.page.evaluate(() => !document.getAnimations().some((x) => x.playState === 'running') && [...document.querySelectorAll('.r, .wd')].every((e) => getComputedStyle(e).opacity === '1'))); await calm.ctx.close()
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
      await page.goto(`${url}#/check`)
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
    }
    ok('app agrees with Python on field photos', same / seen >= 0.95 && seen >= want.length * 0.85, `${same}/${seen} same, ${right}/${seen} correct, ${want.length - seen} refused for quality, largest score gap ${gap.toFixed(2)}`)
    await ctx.close()
  },
}
try { for (const [n, f] of Object.entries(tests)) if (!only || only.split(',').includes(n)) { console.log(`-- ${n}`); try { await f() } catch (e) { ok(n, false, e.message.split('\n')[0]) } } }
finally { await browser.close(); await server.close?.(); server.httpServer.close() }
console.log(failed ? `${failed} failed` : 'all passed'); process.exit(failed ? 1 : 0)
