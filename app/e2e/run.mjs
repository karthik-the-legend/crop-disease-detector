// End-to-end check of the built app in a real browser (Edge or Chrome).
//   npm run build && npm run e2e            screenshots land in e2e/shots
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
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
const crop = (page, i) => page.locator('.crop[data-crop]').nth(i).click()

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
      await page.waitForTimeout(700); await shot(page, `a11y-${theme}-${(name || 'home-used').replaceAll('/', '-')}`)
      const v = (await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa', 'best-practice']).analyze()).violations
      ok(`${name}: accessibility`, !v.length, v.map((x) => `${x.id} x${x.nodes.length} ${x.nodes[0].target} ${x.nodes[0].any?.[0]?.message ?? ''}`).join(' | '))
      const small = await page.evaluate(() => [...document.querySelectorAll('button, a[href], .crop, .steps label, .switch')].map((e) => [e, e.getBoundingClientRect()]).filter(([e, r]) => r.width && (r.height < 48 || r.width < 48) && e.type !== 'range').map(([e]) => (e.innerText || e.className || e.tagName).slice(0, 30)))
      ok(`${name}: tap targets`, !small.length, small.join(' | '))
    }
    await page.locator('.crops').last().waitFor(); await scan('check'); await page.goto(`${url}#/`); await page.locator('.home .shots').first().waitFor(); await scan('home'); await page.goto(`${url}#/check`); await page.locator('.crops').last().waitFor()
    await crop(page, 2); await page.locator('.dock .go').click(); await page.locator('.sheet').waitFor(); await scan('tips'); await page.keyboard.press('Escape')
    await page.getByTestId('gallery').setInputFiles(leaf('Tomato___Early_blight.webp')); await page.locator('.frame canvas').waitFor(); await scan('fit')
    await page.locator('.fit .go').click(); await page.locator('.result').waitFor({ timeout: 60000 }); await scan('result'); await page.locator('.look .pic').first().click(); await page.locator('.zoomer').waitFor(); await scan('enlarged'); for (const [k, n] of [[1, 'example'], [2, 'compare'], [3, 'focus']]) { await page.locator('.zoomer .seg button').nth(k).click(); await scan(n) } await page.keyboard.press('Escape')
    for (const [p, sel] of [['', '.home .recent li'], ['history', '.history .list li'], ['weather', '#town'], ['explore/Rice', '.turn'], ['guide', '.guide li'], ['guide/Rice___Blast', '.steps'], ['settings', '.acc'], ['plan', '.plan .steps'], ['plant/' + await page.evaluate(() => new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { o.result.transaction('checks').objectStore('checks').getAllKeys().onsuccess = (e) => ok(e.target.result[0]) } })), '.field']]) {
      await page.goto(`${url}#/${p}`); await page.locator(sel).first().waitFor(); await scan(p)
    }
    await ctx.close()
  }

const tests = {
  async phone() {
    const { ctx, page } = await open({ width: 375, height: 760 }, null)
    await shot(page, '1-welcome')
    ok('the phone language comes chosen', await page.locator('.pick [lang=en] [aria-pressed=true]').count() === 1); await page.locator('.pick [lang=ta] button').first().click(); ok('Continue follows the language', /[\u0B80-\u0BFF]/.test(await page.locator('.welcome .go').innerText())); await page.locator('.pick [lang=en] button').first().click(); await page.locator('.welcome .go').click(); await page.locator('.hello .go').waitFor(); await page.waitForTimeout(600)
    ok('hello fits', await fits(page)); await shot(page, '1-hello'); await page.locator('.hello .go').click()
    await page.locator('.crops').last().waitFor()
    ok('take photo is off until a crop is chosen', await page.locator('.dock .go').isDisabled())
    await crop(page, 2)
    ok('and on afterwards', await page.locator('.dock .go').isEnabled()); ok('and in view without scrolling', await page.evaluate(() => { const r = document.querySelector('.dock .go').getBoundingClientRect(), t = document.querySelector('.tabs').getBoundingClientRect(); return r.top > 0 && r.bottom <= t.top }))
    ok('home fits', await fits(page)); await shot(page, '2-home')
    await page.getByTestId('gallery').setInputFiles(leaf('Tomato___Early_blight.webp'))
    await page.locator('.frame canvas').waitFor()
    await page.locator('.zoom input').fill('1.6')
    ok('crop screen fits', await fits(page)); await shot(page, '3-fit')
    const t = Date.now()
    await page.locator('.fit .go').click()
    await page.locator('.result').waitFor({ timeout: 60000 })
    console.log('     check took', Date.now() - t, 'ms:', await page.locator('.verdict h1').innerText())
    ok('result fits', await fits(page)); await shot(page, '4-result', true)
    const step = page.locator('.steps label').first()
    if (await step.count()) {
      await step.click(); await page.reload(); await page.locator('.result').waitFor()
      ok('ticked step survives a reload', await page.locator('.steps input').first().isChecked())
      ok('own leaf beside an example', await page.locator('.two .pic').count() === 2); await page.locator('.why button').click(); ok('heat picture shows', await page.locator('.heat').isVisible() && /does not prove/.test(await page.locator('.under').innerText())); await shot(page, '5-heat'); await page.locator('.under .zoom input').first().fill('30'); ok('its strength can be changed', await page.locator('.heat').evaluate((e) => e.style.opacity) === '0.3')
      await page.locator('.zoomer .seg button').nth(2).click(); const at = () => page.locator('.pane > div').evaluateAll((e) => e.map((x) => x.style.transform)); await page.locator('.under .zoom input').fill('2'); let v = await at(); ok('side by side: both photos zoom together', v.length === 2 && v.every((x) => x.includes('scale(2)')), v.join(' | ')); await page.locator('.pane').first().focus(); await page.keyboard.press('ArrowRight'); v = await at(); ok('and each moves on its own, by keys too', v[0] !== v[1]); const bb = await page.locator('.pane').nth(1).boundingBox(); await page.mouse.move(bb.x + 150, bb.y + 100); await page.mouse.down(); await page.mouse.move(bb.x + 190, bb.y + 130, { steps: 4 }); await page.mouse.up(); ok('and by finger', (await at())[1] !== v[1]); await shot(page, '5-compare'); await page.keyboard.press('Escape'); await page.locator('.zoomer').waitFor({ state: 'detached' })
    }
    await page.locator('.result a[href^="#/scan/"]').first().click(); await page.locator('.crops').last().waitFor()
    await checkLeaf(page, leaf('Tomato___healthy.webp'))
    ok('second check links to the first', await page.locator('.then').count() === 1); await shot(page, '6-follow', true)
    await page.locator('.tabs a[href="#/history"]').click(); await page.locator('.history .list li').first().waitFor()
    ok('history lists both', await page.locator('.history .list li').count() === 2); await shot(page, '7-history')
    await page.locator('.history .list .icon').first().click(); await page.locator('dialog .go').click(); ok('cancel keeps the check', await page.locator('.history .list li').count() === 2); await page.locator('.history .list .icon').first().click(); await page.locator('dialog .warnbtn').click(); await page.locator('.toast button').waitFor(); ok('and it is gone from the list', await page.locator('.history .list li').count() === 1); await page.locator('.toast button').click()
    await page.waitForTimeout(300)
    ok('undo restores a deleted check', await page.locator('.history .list li').count() === 2)
    await page.locator('.history .chips').last().locator('button').nth(2).click(); ok('checks can be filtered', await page.locator('.history .list li').count() < 2 || await page.locator('.history .list li').count() === 0); await page.locator('.history .chips').last().locator('button').first().click(); await page.locator('.seek input').fill('zzz'); ok('a search with no match says so', /Nothing found/.test(await page.locator('.history').innerText()))
    await page.goto(`${url}#/settings`); await page.locator('.settings .warnbtn').click(); await page.locator('dialog .warnbtn').click(); await page.waitForTimeout(400); await page.goto(`${url}#/history`); await page.locator('.empty').waitFor(); ok('all checks can be deleted', true); await shot(page, '7-empty')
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
    await page.goto(`${url}#/check`); await page.locator('.crops').last().waitFor()
    await page.getByTestId('gallery').setInputFiles({ name: 'x.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not a photo') })
    await page.locator('.alert').waitFor()
    ok('broken file is explained', /could not be opened/.test(await page.locator('.alert').innerText()))
    await ctx.close()
  },
  async many() {
    const { ctx, page } = await open({ width: 375, height: 760 })
    await crop(page, 2)
    await page.getByTestId('many').setInputFiles(['Late_blight', 'Early_blight', 'healthy', 'Leaf_Mold'].map((n) => leaf(`Tomato___${n}.webp`)))
    await page.locator('.grid4 li').nth(4).waitFor(); await page.locator('.grid4 .icon').first().click(); ok('a photo can be taken out', await page.locator('.grid4 img').count() === 3); await page.getByTestId('more').setInputFiles([{ name: 'l.webp', mimeType: 'image/webp', buffer: readFileSync(leaf('Tomato___Late_blight.webp')) }, { name: 'x.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not a photo') }]); await shot(page, '9-choose'); await page.locator('.many .go').click(); await page.locator('.many .alert').waitFor({ timeout: 60000 })
    ok('all four photos are counted', (await page.locator('.tally:not(.failed) h2 b').allInnerTexts()).reduce((a, t) => a + +t.split('/')[0], 0) === 4); ok('one bad file does not stop the rest', await page.locator('.failed li').count() === 1)
    ok('many fits', await fits(page)); await shot(page, '9-many', true)
    await ctx.close()
  },
  async languages() {
    for (const lang of ['hi', 'te', 'ta', 'kn']) {
      const { ctx, page } = await open({ width: 360, height: 740 }, lang)
      await page.locator('.crops').last().waitFor(); await crop(page, 0)
      ok(`${lang} check fits`, await fits(page)); await shot(page, `lang-${lang}-check`)
      await page.goto(`${url}#/`); await page.locator('.home .shots').first().waitFor(); await page.waitForTimeout(250)
      ok(`${lang} home fits`, await fits(page) && await page.evaluate(() => [...document.querySelectorAll('.tabs [aria-current] span')].every((e) => e.scrollWidth <= e.parentElement.clientWidth + 1))); await shot(page, `lang-${lang}-home`)
      await page.goto(`${url}#/weather`); await page.locator('#town').waitFor(); ok(`${lang} weather fits`, await fits(page)); await shot(page, `lang-${lang}-weather`)
      await page.goto(`${url}#/guide/${encodeURIComponent('Rice___Blast')}`); await page.locator('.steps').first().waitFor()
      ok(`${lang} disease page fits`, await fits(page)); await shot(page, `lang-${lang}-disease`, true)
      await ctx.close()
    }
  },
  async desktop() {
    const { ctx, page } = await open({ width: 1280, height: 820 })
    await page.locator('.crops').last().waitFor(); await crop(page, 2); await shot(page, 'desk-check'); await page.goto(`${url}#/`); await page.locator('.hero').waitFor(); await page.waitForTimeout(1500); await shot(page, 'desk-home'); await page.goto(`${url}#/check`); await page.locator('.crops').last().waitFor()
    await checkLeaf(page, leaf('Tomato___Late_blight.webp')); await page.waitForTimeout(500); await shot(page, 'desk-result')
    await page.goto(`${url}#/guide`); await page.locator('.guide li').first().waitFor(); await page.waitForTimeout(400); await shot(page, 'desk-guide'); await page.locator('.chips button').nth(1).click(); ok('guide can show one crop', await page.locator('.guide > .part').count() === 1); await page.locator('.seek input').fill('blast'); await page.locator('.chips button').first().click(); ok('guide search finds a disease', await page.locator('.lib li').count() >= 1 && /blast/i.test(await page.locator('.lib li').first().innerText())); await page.locator('.seek input').fill(''); await page.locator('.chips button').first().click()
    ok('no missing pictures', await page.evaluate(async () => { const i = [...document.images]; i.forEach((x) => { x.loading = 'eager' }); await Promise.all(i.map((x) => x.decode().catch(() => {}))); return i.every((x) => x.naturalWidth) }))
    await page.goto(`${url}#/settings`); await page.locator('.acc').waitFor(); await shot(page, 'desk-settings'); ok('the side bar has every place', await page.locator('.tabs a:visible').count() === 8)
    await ctx.close()
  },
  async leaves() {
    const { ctx, page } = await open({ width: 360, height: 740 })
    await crop(page, 2); await shot(page, 'home-tips', true)
    await page.locator('.dock .go').click(); await page.locator('.sheet').waitFor(); await page.waitForTimeout(300); await shot(page, 'sheet'); await page.locator('.sheet .go').click(); await page.locator('.cam').waitFor(); ok('photo tips come first, then the camera', true)
    await page.locator('.camless').waitFor(); await shot(page, 'camless'); const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.locator('.camless .go').click()]); ok('without a live camera the phone camera is offered', !!chooser); await chooser.setFiles([]); await page.locator('.cam .icon').click()
    await page.locator('.dock .go').click(); await page.locator('.cam').waitFor(); ok('and the tips only once', await page.locator('.sheet').count() === 0); await page.locator('.cam .icon').click()
    await checkLeaf(page, leaf('Tomato___Septoria_leaf_spot.webp')); await shot(page, 'result-one', true)
    await page.locator('.more a').click(); await page.locator('.add').waitFor(); ok('add leaf fits', await fits(page)); await shot(page, 'add-leaf')
    await checkLeaf(page, leaf('Tomato___Septoria_leaf_spot.webp'))
    ok('the map of leaf one is offered only if it explains the answer shown', await page.evaluate(() => new Promise((done) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { const r = o.result.transaction('checks').objectStore('checks').getAll(); r.onsuccess = () => { const c = r.result.sort((a, b) => b.at - a.at)[0]; done((c.leaves[0].ranked[0].id === c.ranked[0].id) === !!document.querySelector('.why button') || !['sure', 'likely'].includes(c.status)) } } }))); ok('two leaves are combined', /Leaves checked: 2/.test(await page.locator('.leaves').innerText())); await shot(page, 'result-two', true)
    await page.reload(); await page.locator('.leaves').waitFor(); ok('and kept after a reload', await page.locator('.leaves img').count() === 2)
    await page.goto(`${url}#/history`); await page.locator('.history .list li').first().waitFor()
    ok('one plant is one entry', await page.locator('.history .list li').count() === 1)
    await page.evaluate(() => new Promise((done) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => {
      const s = o.result.transaction('checks', 'readwrite').objectStore('checks'); s.openCursor().onsuccess = (e) => { const c = e.target.result; if (c) { c.update({ ...c.value, at: Date.now() - 5 * 864e5 }); c.continue() } else done() } } }))
    await page.goto(`${url}#/`); await page.locator('.home .due').waitFor(); ok('a sick plant is brought back after some days', true); await shot(page, 'home-again')
    await page.locator('.home .due').click(); await page.locator('.field .line').waitFor(); await page.locator('.field input').fill('North field'); await page.waitForTimeout(300); ok('the reminder opens that plant', await fits(page)); await shot(page, 'plant')
    await page.locator('.tabs a[href="#/plan"]').click(); await page.locator('.plan .steps label').first().waitFor(); await page.waitForTimeout(700)
    const count = page.locator('.sum .prog b'), before = await count.innerText(); await page.locator('.plan .steps label').first().click(); await page.waitForTimeout(200)
    ok('ticking a step moves the count', await count.innerText() !== before, `${before} -> ${await count.innerText()}`); await page.reload(); await page.locator('.plan .steps').waitFor()
    ok('and it is remembered', await page.locator('.plan .steps input').first().isChecked()); ok('plan fits', await fits(page)); await shot(page, 'plan', true)
    await page.goto(`${url}#/check`); await page.getByText('My crop is not here').click(); ok('a missing crop leads to a real person', await page.locator('.missing .call').isVisible()); await shot(page, 'home-missing', true)
    await ctx.close()
  },
  async weather() {
    const { ctx, page } = await open({ width: 360, height: 740 })
    const pad = (n) => String(n).padStart(2, '0'), time = Array.from({ length: 72 }, (_, i) => `2026-07-0${1 + Math.floor(i / 24)}T${pad(i % 24)}:00`)
    let asked = ''
    await page.route('**://api.open-meteo.com/**', (r) => { asked = r.request().url(); return r.fulfill({ json: { current: { time: '2026-07-01T09:20', wind_speed_10m: 15, temperature_2m: 30, relative_humidity_2m: 70 }, hourly: { time, precipitation: time.map((_, i) => i === 16 ? 2 : 0), precipitation_probability: time.map(() => 5), wind_speed_10m: time.map((_, i) => i === 9 || i === 32 ? 15 : 4), temperature_2m: time.map(() => 30) } } }) })
    await page.route('**://geocoding-api.open-meteo.com/**', (r) => r.fulfill({ json: /Nowhere/.test(r.request().url()) ? {} : { results: [{ name: 'Guntur', admin1: 'Andhra Pradesh', latitude: 16.29974, longitude: 80.45729 }] } }))
    await page.goto(`${url}#/weather`); await page.locator('#town').fill('Nowhere'); await page.keyboard.press('Enter'); await page.locator('.alert').waitFor()
    ok('an unknown town is explained', /No place/.test(await page.locator('.alert').innerText()))
    await page.locator('#town').fill('Guntur'); await page.keyboard.press('Enter'); await page.locator('.advice').waitFor()
    ok('windy now, so wait for the next good hour', /Wait/.test(await page.locator('.advice').innerText()), (await page.locator('.advice').innerText()).replaceAll('\n', ' / '))
    const hour = page.locator('.hoursrow button'); await hour.nth(1).focus(); await page.keyboard.press('Enter')
    ok('any hour can be opened by keyboard', /good/i.test(await page.locator('.hours .card').first().innerText()), (await page.locator('.hours .card').first().innerText()).replaceAll('\n', ' / '))
    await page.locator('.hours .seg button').nth(1).click(); ok('and tomorrow too', /Tomorrow/.test(await page.locator('.hours .card').first().innerText())); ok('temperature, rain, wind and humidity are shown', await page.locator('.vals div').count() === 4)
    ok('only a rounded position is sent', /latitude=16\.3&longitude=80\.5&/.test(asked)); ok('weather fits', await fits(page)); await shot(page, 'weather', true)
    await page.unroute('**://api.open-meteo.com/**'); await page.route('**://api.open-meteo.com/**', (r) => r.abort()); await page.reload()
    await page.locator('.alert').first().waitFor({ timeout: 30000 }); const said = await page.locator('.alert').first().innerText(); ok('no internet is explained', /Could not get/.test(said) && /out of date/.test(said)); ok('an old forecast is never advice', await page.locator('.vals').isVisible() && await page.locator('.advice').count() === 0); await shot(page, 'weather-old', true)
    await page.evaluate(() => localStorage.removeItem('forecast')); await page.reload(); await page.locator('.alert').first().waitFor({ timeout: 30000 }); ok('with nothing saved, nothing is invented', await page.locator('.vals').count() === 0)
    await ctx.close()
  },
  a11y: () => a11y('light'),
  dark: () => a11y('dark'),
  async theme() {
    const { ctx, page } = await open({ width: 360, height: 740 }, 'en', 'settings', '', { colorScheme: 'dark' })
    const bg = () => page.evaluate(() => getComputedStyle(document.documentElement).backgroundColor), look = page.locator('.settings .seg').first().locator('button'); await look.first().waitFor(); const a = await bg()
    await look.nth(1).click(); const b = await bg(); ok('dark can be chosen', a !== b, `${a} -> ${b}`); await page.reload(); await look.first().waitFor(); ok('and is remembered', await bg() === b)
    await look.first().click(); ok('light again', await bg() === a); await look.nth(2).click(); ok('or as the phone is set', await bg() === b); await look.first().click()
    const h = () => page.locator('h1').evaluate((e) => parseFloat(getComputedStyle(e).fontSize)), small = await h(); await page.locator('.switch').first().click(); ok('larger text', await h() > small * 1.15, `${small} -> ${await h()}`)
    for (const p of ['', 'check', 'history', 'plan', 'weather', 'guide', 'explore/Rice', 'settings']) { await page.goto(`${url}#/${p}`); await page.waitForTimeout(350); ok(`larger text fits: ${p || 'home'}`, await fits(page)); if (!p) await shot(page, 'large-home', true) }
    await page.locator('.switch').nth(1).click(); ok('less movement can be chosen', await page.evaluate(() => document.documentElement.hasAttribute('data-calm')))
    for (const t of ['check', 'history', 'plan', '', 'check', 'plan', 'history', '']) await page.locator(`.tabs a[href="#/${t}"]`).click()
    await page.waitForTimeout(600); ok('fast taps end on the right screen', await page.locator('.home').isVisible() && await page.locator('main > section').count() === 1); await ctx.close()
    for (const l of ['en', 'hi', 'te', 'ta', 'kn']) {
      const c = await browser.newContext({ viewport: { width: 320, height: 568 }, serviceWorkers: 'block' }), q = await c.newPage(); await q.goto(url); await q.locator(`.pick [lang=${l}] button`).first().click(); await q.waitForTimeout(500); ok(`${l} 320 language screen fits`, await fits(q)); await shot(q, `welcome-${l}-320`)
      await q.locator('.welcome .go').click(); await q.locator('.hello .go').waitFor(); await q.waitForTimeout(500); ok(`${l} 320 welcome fits`, await fits(q)); await shot(q, `hello-${l}-320`); await c.close()
    }
    const calm = await open({ width: 360, height: 740 }, 'en', '', '', { reducedMotion: 'reduce' }); await calm.page.locator('.tiles').waitFor(); await calm.page.waitForTimeout(150)
    ok('reduced motion: nothing runs and all is shown', await calm.page.evaluate(() => !document.getAnimations().some((x) => x.playState === 'running') && [...document.querySelectorAll('.r')].every((e) => getComputedStyle(e).opacity === '1'))); await calm.ctx.close()
  },
  /** A pretend camera: the browser's own moving test picture. */
  async camera() {
    const b2 = await chromium.launch({ channel: process.env.E2E_CHANNEL ?? 'msedge', args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] }), ctx = await b2.newContext({ viewport: { width: 375, height: 760 }, serviceWorkers: 'block', permissions: ['camera'] }), page = await ctx.newPage()
    await page.addInitScript(() => { localStorage.setItem('lang', 'en'); localStorage.setItem('tips', '1'); localStorage.setItem('crop', 'Tomato') }); await page.goto(`${url}#/check/camera`)
    await page.locator('.snap:enabled').waitFor({ timeout: 15000 }); await page.waitForTimeout(1200); ok('live camera opens straight from Home', await page.locator('.view video').evaluate((v) => v.videoWidth > 0)); ok('the hint is about the picture in view', (await page.locator('.hint').innerText()).length > 5, await page.locator('.hint').innerText()); await shot(page, 'camera')
    await page.evaluate(() => { window.track = document.querySelector('video').srcObject.getTracks()[0] }); await page.locator('.snap').click(); await page.locator('.frame canvas').waitFor(); ok('the photo goes to the framing screen', await fits(page)); ok('and the camera is switched off', await page.evaluate(() => window.track.readyState === 'ended')); await shot(page, 'camera-fit')
    await b2.close()
  },
  /** The live hints, with a real leaf photo in front of a pretend camera: near, far, dark, blurred. */
  async hints() {
    const { default: sharp } = await import('sharp'), src = leaf('Tomato___Early_blight.webp'), at = (n) => join(shots, `cam-${n}.mjpeg`), grey = { r: 120, g: 120, b: 124 }
    const near = () => sharp(src).resize(1000, 1000), wide = async (x, bg = grey) => sharp(await x.png().toBuffer()).flatten().toBuffer().then((b) => sharp({ create: { width: 1280, height: 1000, channels: 3, background: bg } }).composite([{ input: b }]).jpeg({ quality: 90 }).toBuffer())
    const films = { good: await wide(near()), far: await wide(sharp(src).resize(430, 430)), dark: await wide(near().linear(.09), { r: 4, g: 4, b: 4 }), blurry: await wide(near().blur(28)) }, say = { good: /look fine/, far: /Move closer/, dark: /too dark/, blurry: /blurry/ }
    for (const [n, jpg] of Object.entries(films)) {
      writeFileSync(at(n), Buffer.concat(Array(12).fill(jpg)))
      const b2 = await chromium.launch({ channel: process.env.E2E_CHANNEL ?? 'msedge', args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', `--use-file-for-fake-video-capture=${at(n)}`] }), ctx = await b2.newContext({ viewport: { width: 375, height: 760 }, serviceWorkers: 'block', permissions: ['camera'] }), page = await ctx.newPage()
      await page.addInitScript(() => { localStorage.setItem('lang', 'en'); localStorage.setItem('tips', '1'); localStorage.setItem('crop', 'Tomato'); window.said = []; const v = [{ lang: 'hi-IN', name: 'x' }, { lang: 'en-IN', name: 'y' }]; Object.defineProperty(window, 'speechSynthesis', { value: { getVoices: () => v, cancel() {}, speak(u) { window.said.push([u.text, u.lang]); setTimeout(() => u.onend?.(), 50) } } }); window.SpeechSynthesisUtterance = class { constructor(t) { this.text = t } } })
      await page.goto(`${url}#/check/camera`); await page.locator('.snap:enabled').waitFor({ timeout: 15000 }); await page.waitForTimeout(1000); const h = await page.locator('.hint').innerText(); ok(`camera, ${n}: the hint is right`, say[n].test(h), h); await shot(page, `hint-${n}`)
      if (n === 'dark') { ok('voice help is quiet until asked for', !(await page.evaluate(() => window.said.length))); await page.locator('.say-it').click(); await page.waitForTimeout(3200); const s = await page.evaluate(() => window.said); ok('voice help says the hint once, not again and again', s.length === 1 && say.dark.test(s[0][0]), JSON.stringify(s)) }
      if (n === 'good') { const r = await page.evaluate(() => { const q = (x) => document.querySelector(x).getBoundingClientRect(), f = q('.leafframe'), v = q('.view'), s = q('.snap'); return { square: Math.abs(f.width - f.height) < 1, inside: f.top >= v.top && f.bottom <= v.bottom, snap: s.width, free: document.elementFromPoint(f.x + f.width / 2, f.bottom - 4).closest('.view') !== null } }); ok('the frame is square, whole and never covered', r.square && r.inside && r.free && r.snap >= 72, JSON.stringify(r))
        await page.locator('.snap').click(); await page.locator('.frame canvas').waitFor(); await page.waitForTimeout(500); await shot(page, 'hint-fit'); ok('the framing screen says the photo is usable', await page.locator('.checks .yes').count() === 3)
        for (const [w, hh] of [[320, 568], [740, 360]]) { await page.setViewportSize({ width: w, height: hh }); await page.goto(`${url}#/`); await page.goto(`${url}#/check/camera`); await page.reload(); await page.locator('.snap:enabled').waitFor({ timeout: 15000 }); await page.waitForTimeout(900); const o = await page.evaluate(() => { const s = document.querySelector('.snap').getBoundingClientRect(), f = document.querySelector('.leafframe').getBoundingClientRect(); return { seen: s.bottom <= innerHeight && s.right <= innerWidth, frame: Math.round(f.width) } }); ok(`camera at ${w}x${hh}: shutter in reach, frame large`, o.seen && o.frame >= 180, JSON.stringify(o)); await shot(page, `hint-${w}`) } }
      await b2.close()
    }
  },
  /** Photos that cannot give an answer, and what the farmer is told. */
  async faults() {
    const { default: sharp } = await import('sharp'), { ctx, page } = await open({ width: 360, height: 640 }), src = leaf('Tomato___Early_blight.webp'); await crop(page, 2)
    const give = async (name, buffer) => page.getByTestId('gallery').setInputFiles({ name, mimeType: 'image/jpeg', buffer }), seen = (sel) => page.evaluate((x) => { const r = document.querySelector(x)?.getBoundingClientRect(); return !!r && r.top >= 0 && r.bottom <= (document.querySelector('.tabs').getBoundingClientRect().top || innerHeight) + 1 }, sel)
    for (const [n, buffer, want] of [['bright', await sharp(src).resize(600).linear(.1, 235).jpeg().toBuffer(), /too bright/], ['blurry', await sharp(src).resize(600).blur(20).jpeg().toBuffer(), /blurry/], ['noPlant', await sharp({ create: { width: 500, height: 500, channels: 3, background: '#7a7a80' } }).jpeg().toBuffer(), /No leaf found/]]) {
      await give(`${n}.jpg`, buffer); await page.locator('.frame canvas').waitFor(); await page.waitForTimeout(450); ok(`${n}: told before the check`, want.test(await page.locator('.fit-side').innerText()) && await page.locator('.checks .no').count() === 1); await page.locator('.fit .go').click(); await page.locator('.fit .alert').waitFor(); ok(`${n}: and refused by the check`, want.test(await page.locator('.fit .alert').innerText())); ok(`${n}: check button in view`, await seen('.fit .go')); await shot(page, `fault-${n}`); await page.locator('.bar .icon').click(); await page.locator('.crops').last().waitFor() }
    for (const [n, buffer] of [['a.pdf', Buffer.from('%PDF-1.4 x')], ['empty.jpg', Buffer.alloc(0)], ['half.jpg', readFileSync(src).subarray(0, 300)]]) { await give(n, buffer); await page.locator('.alert').waitFor(); ok(`${n}: explained where it can be seen`, /could not be opened/.test(await page.locator('.alert').innerText()) && await seen('.alert')); if (n === 'a.pdf') await shot(page, 'fault-file'); await crop(page, 3); ok('and gone after the next choice', await page.locator('.alert').count() === 0); await crop(page, 2) }
    await ctx.close()
    const f = await open({ width: 360, height: 640 }, 'en', '', '', { serviceWorkers: 'block' }); await f.page.route('**/*.onnx', (r) => r.abort()); f.page.removeAllListeners('console'); await f.page.goto(`${url}#/check`); await f.page.locator('.crops').last().waitFor(); await crop(f.page, 2); await f.page.getByTestId('gallery').setInputFiles(src); await f.page.locator('.fit .go').click(); await f.page.locator('.fit .alert').waitFor({ timeout: 60000 }); ok('checker that did not load is explained, no answer is made up', /did not load/.test(await f.page.locator('.fit .alert').innerText()) && !(await f.page.locator('.result').count())); await shot(f.page, 'fault-model'); await f.ctx.close()
  },
  /** Faults found in the audit of 29 December 2026: each has a check here, so it cannot come back. */
  async audit() {
    const day = (n) => new Date(Date.now() - n * 864e5), box = (page) => page.evaluate(() => new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { const r = o.result.transaction('checks').objectStore('checks').getAll(); r.onsuccess = () => ok(r.result) } }))
    const put = (page, rows) => page.evaluate((rows) => new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onupgradeneeded = () => o.result.createObjectStore('checks'); o.onsuccess = () => { const t = o.result.transaction('checks', 'readwrite'), s = t.objectStore('checks'); for (const r of rows) s.put({ crop: r.ranked[0].id.split('___')[0], cam: [], photo: './ref/Tomato___healthy.webp', done: [], status: 'sure', ...r }, r.id); t.oncomplete = ok } }), rows)
    const EB = [{ id: 'Tomato___Early_blight', p: .9 }], OK = [{ id: 'Tomato___healthy', p: .9 }]
    { const { ctx, page } = await open({ width: 375, height: 760 }, 'xx', '%E0%A4%A'); await page.locator('.welcome').waitFor(); ok('an unknown saved language starts at the language choice', true); await ctx.close() }
    { const { ctx, page } = await open({ width: 375, height: 760 }, 'en', '%E0%A4%A'); await page.locator('.home').waitFor(); ok('a broken link opens Home', true)
      await page.goto(`${url}#/result/not-there`); await page.getByText('Nothing found').waitFor({ timeout: 8000 }); ok('a result that is gone says so', await page.locator('main a.go').isVisible()); await ctx.close() }
    { const { ctx, page } = await open({ width: 375, height: 760 }, 'en', ''); await page.locator('.home').waitFor(); await put(page, [{ id: 'a', at: +day(9), ranked: EB }, { id: 'b', at: +day(5), ranked: EB, prev: 'a' }, { id: 'c', at: +day(1), ranked: OK, prev: 'b' }, { id: 'z', at: +day(2), ranked: EB, crop: 'Tomato' }])
      await page.goto(`${url}#/plan`); await page.reload(); await page.locator('.plan .sum').waitFor(); ok('a plant found healthy later is no longer on the to-do list', await page.locator('.plan .strip button').count() === 0 && (await page.locator('.plan .sum a').getAttribute('href')).endsWith('/z'))
      const shown = await page.locator('.plan .row small').first().innerText(), want = await page.evaluate((t) => new Date(t).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' }), +day(2) + 3 * 864e5); ok('the next look is three days after the check', shown === want, `${shown} / ${want}`)
      await page.evaluate(() => sessionStorage.setItem('last', JSON.stringify({ id: 'b', photo: 'secret' }))); await page.goto(`${url}#/history`); await page.locator('.history .list li').first().waitFor(); await page.locator('.history .list li', { has: page.locator('a[href$="/b"]') }).locator('.icon').click(); await page.locator('dialog .warnbtn').click(); await page.locator('.toast button').waitFor()
      let all = await box(page); ok('deleting removes the check and every copy of its photo', !all.some((c) => c.id === 'b') && !(await page.evaluate(() => sessionStorage.getItem('last')))); ok('and the plant keeps its timeline', all.find((c) => c.id === 'c').prev === 'a'); await page.locator('.toast button').click(); await page.waitForTimeout(400); all = await box(page); ok('undo puts everything back', all.length === 4 && all.find((c) => c.id === 'c').prev === 'b'); await ctx.close() }
    { const { default: sharp } = await import('sharp'), { ctx, page } = await open({ width: 375, height: 760 }), side = await sharp({ create: { width: 600, height: 600, channels: 3, background: '#3c8c32' } }).composite([{ input: await sharp({ create: { width: 600, height: 150, channels: 3, background: '#c03020' } }).png().toBuffer(), top: 0, left: 0 }]).png().toBuffer()
      await crop(page, 2); await page.getByTestId('gallery').setInputFiles({ name: 'turned.jpg', mimeType: 'image/jpeg', buffer: await sharp(side).withMetadata({ orientation: 6 }).jpeg().toBuffer() }); await page.locator('.frame canvas').waitFor(); await page.waitForTimeout(300); const at = await page.locator('.frame canvas').evaluate((c) => [[600, 320], [40, 320], [320, 40]].map(([x, y]) => [...c.getContext('2d').getImageData(x, y, 1, 1).data])); ok('a photo taken with the phone turned stands upright', at[0][0] > 150 && at[1][1] > 100 && at[1][0] < 100, JSON.stringify(at)); await ctx.close() }
    { const { ctx, page } = await open({ width: 375, height: 760 }); await page.addInitScript(() => { IDBObjectStore.prototype.put = () => { throw new DOMException('full', 'QuotaExceededError') } }); await page.reload(); await page.locator('.crops').last().waitFor(); await crop(page, 2); await checkLeaf(page, leaf('Tomato___Early_blight.webp')); ok('a full phone: the answer is shown, and that it was not saved', /could not be saved/.test(await page.locator('.result').innerText()) && /Early blight/.test(await page.locator('.verdict').innerText())); await ctx.close() }
    { const { ctx, page } = await open({ width: 375, height: 760 }, 'en', 'weather', '', { serviceWorkers: 'block' }), wx = (deg) => { const time = Array.from({ length: 72 }, (_, i) => `2026-07-0${1 + Math.floor(i / 24)}T${String(i % 24).padStart(2, '0')}:00`); return { current: { time: '2026-07-01T07:00', wind_speed_10m: 4, temperature_2m: deg, relative_humidity_2m: 60 }, hourly: { time, precipitation: time.map(() => 0), precipitation_probability: time.map(() => 5), wind_speed_10m: time.map(() => 4), temperature_2m: time.map(() => deg) } } }; let asked = 0
      await page.route('**://geocoding-api.open-meteo.com/**', (r) => r.fulfill({ json: { results: [{ name: 'Rampur', admin1: 'Uttar Pradesh', admin2: 'Rampur', latitude: 28.8, longitude: 79 }, { name: 'Rampur', admin1: 'Himachal Pradesh', admin2: 'Shimla', latitude: 31.4, longitude: 77.6 }] } })); await page.route('**://api.open-meteo.com/**', async (r) => { asked++; const old = r.request().url().includes('28.8'); if (old) await new Promise((k) => setTimeout(k, 2500)); await r.fulfill({ json: wx(old ? 11 : 22) }).catch(() => {}) })
      const seek = async (n) => { await page.locator('#town').fill('Rampur'); await page.locator('form .alt').click(); await page.locator('.found button').nth(n).click() }; await page.locator('#town').fill('Rampur'); await page.locator('form .alt').click(); await page.locator('.found button').first().waitFor(); ok('two towns with one name: the farmer chooses, by district and state', (await page.locator('.found button').allInnerTexts()).join('|') === 'Rampur, Uttar Pradesh|Rampur, Shimla, Himachal Pradesh', (await page.locator('.found button').allInnerTexts()).join('|')); await shot(page, 'towns')
      await page.locator('.found button').nth(0).click(); await page.getByText('Change place').click(); await seek(1); await page.locator('.deg').waitFor(); await page.waitForTimeout(3000); ok('a slow answer for the last town never lands under the new one', /22/.test(await page.locator('.deg').innerText()) && /Himachal/.test(await page.locator('.sky').innerText())); ok('the forecast says when it was fetched', /Updated: \d/.test(await page.locator('.sky').innerText()))
      const before = asked; await page.evaluate(() => { const now = Date.now; Date.now = () => now() + 45 * 6e4; document.dispatchEvent(new Event('visibilitychange')) }); await page.waitForTimeout(800); ok('coming back after 45 minutes fetches it again', asked > before); await ctx.close() }
  },
  /** A camera that is busy, refused, or fails while starting, and one opened again and again. */
  async cameras() {
    const { chromium: c } = await import('playwright-core'), b = await c.launch({ channel: 'msedge', args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] })
    const start = async (how) => { const ctx = await b.newContext({ viewport: { width: 360, height: 740 }, serviceWorkers: 'block', permissions: ['camera'] }), page = await ctx.newPage(); await page.addInitScript((how) => { localStorage.setItem('lang', 'en'); localStorage.setItem('tips', '1'); localStorage.setItem('crop', 'Tomato'); window.asked = 0; window.tracks = []; window.how = how
        const md = navigator.mediaDevices, real = md.getUserMedia.bind(md); md.getUserMedia = async (o) => { window.asked++; if (window.how === 'refused') throw new DOMException('x', 'NotAllowedError'); if (window.how === 'busy' || (window.how === 'once' && window.asked === 1)) throw new DOMException('x', 'NotReadableError'); const s = await real(o); window.tracks.push(...s.getTracks()); return s }
        const play = HTMLMediaElement.prototype.play; HTMLMediaElement.prototype.play = function () { return window.how === 'noplay' ? Promise.reject(new DOMException('x', 'AbortError')) : play.call(this) } }, how); await page.goto(`${url}#/check/camera`); return { ctx, page, on: () => page.evaluate(() => window.tracks.filter((t) => t.readyState === 'live').length) } }
    { const { ctx, page } = await start('once'); await page.locator('.snap:enabled').waitFor({ timeout: 8000 }); ok('a camera that is busy for a moment is tried again and opens', await page.evaluate(() => window.asked) === 2); await ctx.close() }
    { const { ctx, page } = await start('refused'); await page.locator('.camless').waitFor({ timeout: 3000 }); await page.waitForTimeout(1000); ok('a refused camera is not asked for again and again', await page.evaluate(() => window.asked) === 1); await ctx.close() }
    { const { ctx, page, on } = await start('noplay'); await page.locator('.camless').waitFor({ timeout: 8000 }); ok('a camera that cannot start is switched off, and the phone camera is offered', await on() === 0 && await page.locator('.camless .go').isVisible()); await page.evaluate(() => { window.how = ''; document.dispatchEvent(new Event('visibilitychange')) }); await page.locator('.snap:enabled').waitFor({ timeout: 8000 }); ok('and works again after coming back to the app', true); await ctx.close() }
    { const { ctx, page, on } = await start(''); for (let i = 0; i < 8; i++) { await page.locator('.snap:enabled').waitFor({ timeout: 15000 }); await page.evaluate(() => { location.hash = '/' }); await page.locator('.home').waitFor(); if (i % 2) await page.waitForTimeout(300); await page.evaluate(() => { location.hash = '/check/camera' }) } await page.locator('.snap:enabled').waitFor({ timeout: 15000 }); ok('opened nine times in a row, one camera on', await on() === 1); await page.evaluate(() => { location.hash = '/' }); await page.locator('.home').waitFor(); await page.waitForTimeout(400); ok('and off after leaving', await on() === 0); await ctx.close() }
    await b.close()
  },
  /** Listening, changing language half way, being interrupted during a check, and very large system text. Automated, not a study with farmers. */
  async journeys() {
    { const { ctx, page } = await open({ width: 375, height: 760 }, 'hi'); await page.addInitScript(() => { window.said = []; window.voices = ['hi-IN']; Object.defineProperty(window, 'speechSynthesis', { value: { getVoices: () => window.voices.map((lang) => ({ lang, name: lang, localService: true })), cancel() { window.last?.onerror?.({ error: 'canceled' }) }, speak(u) { window.last = u; window.said.push([u.text, u.lang]) } } }); window.SpeechSynthesisUtterance = class { constructor(t) { this.text = t } } }); await page.reload(); await page.locator('.crops').last().waitFor()
      await crop(page, 2); await checkLeaf(page, leaf('Tomato___Early_blight.webp')); const name = await page.locator('.verdict h1').innerText(), steps = await page.locator('.steps').first().locator('li span').allInnerTexts(), b = page.locator('.tools button').first(); await b.click(); await page.waitForTimeout(150); const said = await page.evaluate(() => window.said[0])
      ok('Hindi: Listen reads the name and every step on the screen, in Hindi', said?.[1] === 'hi-IN' && said[0].includes(name) && steps.length > 1 && steps.every((x) => said[0].includes(x.trim())), JSON.stringify(said)?.slice(0, 120)); const on = await b.innerText(); await b.click(); await page.waitForTimeout(150); ok('and a second tap stops it', await b.innerText() !== on && await page.locator('.result .note[role=status]').count() === 0)
      await page.evaluate(() => { window.voices = [] }); await b.click(); await page.locator('.result .note[role=status]').waitFor({ timeout: 4000 }); ok('a phone without a Hindi voice says so', true)
      const at = page.url(), photo = await page.locator('.pic img').first().getAttribute('src'); await page.goto(`${url}#/settings`); await page.locator('.langs label', { hasText: 'தமிழ்' }).click(); await page.goto(at); await page.locator('.result').waitFor(); ok('language changed half way: same leaf, same answer, now in Tamil', (await page.locator('.verdict h1').innerText()).includes('முன் இலைக்கருகல்') && await page.locator('.pic img').first().getAttribute('src') === photo && await page.evaluate(() => document.documentElement.lang) === 'ta'); await ctx.close() }
    { const { ctx, page } = await open({ width: 375, height: 760 }); await crop(page, 2); await page.getByTestId('gallery').setInputFiles(leaf('Tomato___Late_blight.webp')); await page.locator('.frame canvas').waitFor(); await page.locator('.fit .go').click(); await page.reload(); await page.locator('.crops, .result').last().waitFor(); ok('the app is closed during a check: it opens again and nothing is made up', !await page.locator('.result').count()); await page.goto(`${url}#/history`); await page.waitForTimeout(400); ok('and no half result is saved', await page.locator('.history .list li').count() === 0)
      await page.goto(`${url}#/check`); if (!await page.locator('.crop[aria-pressed=true]').count()) await crop(page, 2); await checkLeaf(page, leaf('Tomato___Late_blight.webp')); ok('and the next check works', (await page.locator('.verdict h1').innerText()).includes('Late blight')); await ctx.close() }
    for (const lang of ['en', 'ta']) { const { ctx, page } = await open({ width: 360, height: 740 }, lang); await page.addInitScript(() => { const big = new MutationObserver(() => { if (document.head) { big.disconnect(); const st = document.createElement('style'); st.textContent = ':root { font-size: 200% !important }'; document.head.append(st) } }); big.observe(document, { childList: true, subtree: true }) }); await page.reload(); const wide = []; await page.locator('.crops').last().waitFor(); await crop(page, 2); await checkLeaf(page, leaf('Tomato___Early_blight.webp')); const id = page.url().split('/').pop(); await page.waitForTimeout(700); await shot(page, `text200-result-${lang}`); for (const h of ['', 'check', 'history', 'plan', 'guide', 'guide/Tomato___Early_blight', 'settings', 'weather', `result/${id}`, `plant/${id}`, 'explore/Tomato']) { await page.goto(`${url}#/${h}`); await page.waitForTimeout(250); if (await page.evaluate(() => { const t = [...document.querySelectorAll('.tabs a span')].filter((e) => e.checkVisibility()).map((e) => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect() }); return t.some((r, i) => i && r.left < t[i - 1].right) })) wide.push(`${h || 'home'} labels overlap`); const w = await page.evaluate(() => document.documentElement.scrollWidth); if (w > 361) wide.push(`${h || 'home'} ${w} ${await page.evaluate(() => { const r = [...document.querySelectorAll('#root *')].filter((e) => e.checkVisibility() && !e.closest('.chips, .strip, svg, .sr') && e.getBoundingClientRect().right > 361); return r.filter((e) => ![...e.children].some((c) => r.includes(c))).slice(0, 5).map((e) => `${e.tagName}.${e.className}<${e.parentElement.className}`).join(' ') })}`) } await shot(page, `text200-${lang}`); ok(`${lang}: text at 200% never makes the page wider than the phone`, !wide.length, wide.join(', ')); await ctx.close() }
  },
  /** "Your photos stay on this phone": every request made during a whole check, many photos and all screens is written down. */
  async privacy() {
    const { ctx, page } = await open({ width: 375, height: 760 }, 'en', 'check', '', { serviceWorkers: 'block' }), away = [], sent = []; page.on('request', (r) => { if (/^(blob|data):/.test(r.url())) return; if (!r.url().startsWith(url)) away.push(r.url()); if (r.method() !== 'GET' || r.postData()) sent.push(r.url()) })
    await crop(page, 2); await checkLeaf(page, leaf('Tomato___Late_blight.webp')); await page.locator('.tools button').nth(1).click(); await page.keyboard.press('Escape'); for (const h of ['', 'history', 'plan', 'guide', 'settings', 'explore/Tomato', 'weather']) { await page.goto(`${url}#/${h}`); await page.waitForTimeout(500) }
    ok('nothing leaves the phone during a check or on any screen', !away.length && !sent.length, [...away, ...sent].slice(0, 4).join(' '))
    await page.route('**://*.open-meteo.com/**', (r) => r.abort()); await page.locator('#town').fill('Guntur'); await page.locator('form .alt').click(); await page.waitForTimeout(500); await page.evaluate(() => { localStorage.place = '{"name":"x","lat":16.3,"lon":80.5}' }); await page.reload(); await page.waitForTimeout(800)
    ok('weather sends only a town name or a rough position', away.length >= 2 && away.every((u) => /^https:\/\/(geocoding-)?api\.open-meteo\.com\//.test(u)) && away.filter((u) => u.includes('latitude')).every((u) => /latitude=\d+\.\d&longitude=\d+\.\d&/.test(u)) && !sent.length, away.map((u) => u.slice(0, 90)).join(' ')); await ctx.close()
  },
  /** Turning the 3D plant: by finger, keys and buttons; and the still picture when there is no WebGL. */
  async plant3d() {
    const { ctx, page } = await open({ width: 375, height: 760 }, 'en', 'explore/Tomato'), pic = () => page.locator('.turn').screenshot().then((b) => b.toString('base64'))
    await page.locator('.turn .live').waitFor({ timeout: 20000 }); await page.waitForTimeout(500); const a = await pic(); const box = await page.locator('.turn').boundingBox()
    await page.mouse.move(box.x + 120, box.y + 120); await page.mouse.down(); await page.mouse.move(box.x + 240, box.y + 130, { steps: 5 }); await page.mouse.up(); await page.waitForTimeout(200); const b = await pic(); ok('dragging turns the plant', a !== b)
    await page.locator('.turn').focus(); await page.keyboard.press('ArrowLeft'); await page.waitForTimeout(200); ok('arrow keys turn it', await pic() !== b); await page.getByText('Reset').click(); await page.waitForTimeout(200); await page.getByText('Back side').click(); ok('front and back', await page.getByText('Front').isVisible())
    await page.getByRole('button', { name: 'Leaf', exact: true }).click(); await page.waitForTimeout(400); await shot(page, 'leaf3d'); ok('viewer fits', await fits(page))
    await page.getByRole('button', { name: 'Side veins' }).click(); await page.waitForTimeout(1200); const at = await page.evaluate(() => { const p = document.querySelector('.pin').getBoundingClientRect(), t = document.querySelector('.turn').getBoundingClientRect(); return [(p.x - t.x) / t.width, (p.y - t.y) / t.height] }); ok('a leaf part is brought to the middle and named', at.every((x) => x > .4 && x < .6) && await page.locator('.pin').innerText() === 'Side veins', at.map((x) => x.toFixed(2)).join(' ')); await shot(page, 'leaf3d-veins')
    ok('real photos sit next to the drawing', await page.locator('.photos li').count() > 5 && await page.locator('.photos a').first().getAttribute('href').then((h) => h.startsWith('#/guide/Tomato'))); await page.getByRole('button', { name: 'Reset' }).click(); ok('reset lets go of the part', await page.locator('.pin').count() === 0)
    const wind = page.getByRole('button', { name: 'Breeze' }), frames = async () => { const p = page.locator('.turn canvas'); const a = await p.screenshot().then(String); await page.waitForTimeout(500); return a !== await p.screenshot().then(String) }
    await page.waitForTimeout(1200); ok('the breeze moves the leaf', await frames()); await wind.click(); await page.waitForTimeout(3500); ok('and can be switched off', !await frames() && await wind.getAttribute('aria-pressed') === 'false')
    await page.evaluate(() => document.querySelector('.turn canvas').getContext('webgl').getExtension('WEBGL_lose_context').loseContext()); await page.waitForTimeout(700); ok('if the phone takes the 3D away the still picture is back', await page.locator('.turn img').evaluate((i) => getComputedStyle(i).opacity > .9) && await page.locator('.ctl .zoom').count() === 0); await ctx.close()
    const calm = await open({ width: 375, height: 760 }, 'en', 'explore/Grape', '', { reducedMotion: 'reduce' }), draws = () => calm.page.evaluate(() => window.draws); await calm.page.addInitScript(() => { window.draws = 0; const d = WebGLRenderingContext.prototype.drawElements; WebGLRenderingContext.prototype.drawElements = function (...a) { window.draws++; return d.apply(this, a) } }); await calm.page.reload(); await calm.page.locator('.turn .live').waitFor({ timeout: 20000 }); await calm.page.waitForTimeout(1200); const d1 = await draws(); await calm.page.waitForTimeout(1200); ok('less motion: the plant stands still until asked', d1 > 0 && d1 === await draws() && await calm.page.getByRole('button', { name: 'Breeze' }).getAttribute('aria-pressed') === 'false', `${d1} draws`)
    await calm.page.getByRole('button', { name: 'Breeze' }).click(); await calm.page.waitForTimeout(700); ok('and moves when asked', await draws() > d1 + 6); await calm.ctx.close()
    const no = await open({ width: 375, height: 760 }, 'en', ''); await no.page.addInitScript(() => { const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (t, ...r) { return t === 'webgl' ? null : g.call(this, t, ...r) } }); await no.page.goto(`${url}#/explore/Rice`); await no.page.reload(); await no.page.waitForTimeout(900)
    ok('without WebGL the still plant is shown', await no.page.locator('.turn img').evaluate((i) => i.naturalWidth > 0 && getComputedStyle(i).opacity === '1') && await no.page.locator('.ctl .zoom').count() === 0); await no.ctx.close()
  },
  async sizes() {
    for (const [w, h] of [[320, 568], [360, 800], [412, 915], [844, 390], [768, 1024], [1024, 768], [1440, 900], [1920, 1080]]) {
      const { ctx, page } = await open({ width: w, height: h }, 'ta', ''), bad = []
      for (const p of ['', 'check', 'history', 'plan', 'weather', 'guide', 'guide/Rice___Blast', 'explore/Grape', 'settings']) { await page.goto(`${url}#/${p}`); await page.waitForTimeout(300); if (!await fits(page)) bad.push(p || 'home')
        const cut = await page.evaluate(() => [...document.querySelectorAll('button, .go, .alt, h1, h2, .tabs span')].filter((e) => e.clientWidth && e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).overflow !== 'visible').length); if (cut) bad.push(`${p} cut x${cut}`)
        await page.evaluate(() => scrollTo(0, 1e6)); const hid = await page.evaluate(() => { const t = document.querySelector('.tabs').getBoundingClientRect(), l = document.querySelector('main').lastElementChild?.getBoundingClientRect(); return innerWidth < 900 && l && l.bottom > t.top + 1 }); if (hid) bad.push(`${p || 'home'} under the bar`) }
      ok(`Tamil ${w} x ${h}`, !bad.length, bad.join(', ')); await ctx.close()
    }
  },
  async offline() {
    const { ctx, page } = await open({ width: 375, height: 760 })
    await page.evaluate(() => navigator.serviceWorker.ready)
    await page.waitForFunction(() => navigator.serviceWorker.controller, null, { timeout: 60000 })
    await ctx.setOffline(true); await page.reload(); await page.locator('.crops').last().waitFor()
    ok('and says that there is no internet', /Leaf checks still work/.test(await page.locator('.net').innerText()))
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
      await page.locator('.result, .fit .alert').first().waitFor({ timeout: 60000 })
      if (await page.locator('.fit .alert').count()) { await page.locator('.bar .icon').first().click(); continue }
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
/** One group for each language: words-ta ... No word cut in the middle, no clipped button, no two buttons that touch: every main screen, five languages, three widths. */
const words = async (lang) => {
    const faults = () => { const bad = new Set(), seen = (e) => e.checkVisibility() && e.getClientRects().length && !e.closest('.sr'), w = document.createTreeWalker(document.querySelector('#root'), NodeFilter.SHOW_TEXT), g = document.createRange()
      while (w.nextNode()) { const n = w.currentNode; if (!seen(n.parentElement)) continue; for (const m of n.data.matchAll(/[^\s\-\u00ad\u2010\/]+/g)) { if (n.data[m.index - 1] === '\u00ad') continue; g.setStart(n, m.index); g.setEnd(n, m.index + m[0].length); const tops = [...g.getClientRects()].filter((r) => r.width > 1).map((r) => r.top); if (tops.length > 1 && Math.max(...tops) - Math.min(...tops) > 6) bad.add(`cut: ${m[0]}`) } }
      const b = [...document.querySelectorAll('#root button, #root a')].filter(seen); for (const e of b) if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth && getComputedStyle(e).display !== 'inline') bad.add(`clipped: ${e.innerText.slice(0, 24)}`)
      for (const e of document.querySelectorAll('#root .seg button, #root .tabs a, #root .chip')) if (seen(e) && (e.offsetWidth < 47.5 || e.offsetHeight < 47.5)) bad.add(`small: ${e.innerText} ${e.offsetWidth}x${e.offsetHeight}`)
      const r = b.filter((e) => /\b(go|alt|warnbtn)\b/.test(e.className)).map((e) => [e, e.getBoundingClientRect()]); for (const [a, x] of r) for (const [c, y] of r) if (a !== c && y.top >= x.bottom - 1 && y.top < x.bottom + 7 && x.left < y.right && y.left < x.right) bad.add(`touching: ${a.innerText} / ${c.innerText}`); return [...bad] }
    const row = { id: 'w1', at: Date.now(), crop: 'Tomato', status: 'sure', ranked: [{ id: 'Tomato___Early_blight', p: .9 }, { id: 'Tomato___Late_blight', p: .1 }], cam: [], photo: './ref/Tomato___Early_blight.webp', done: [] }
    { const { ctx, page } = await open({ width: 360, height: 740 }, lang, '', '', { serviceWorkers: 'block' }), found = []; await page.locator('.home').waitFor(); const look = async (n) => { for (const w of [320, 360, 390]) { await page.setViewportSize({ width: w, height: 740 }); await page.waitForTimeout(60); for (const f of await page.evaluate(faults)) found.push(`${n} ${w} ${f}`) } }
      await look('home first'); await page.evaluate((r) => new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onupgradeneeded = () => o.result.createObjectStore('checks'); o.onsuccess = () => { const t = o.result.transaction('checks', 'readwrite'); t.objectStore('checks').put(r, r.id); t.oncomplete = ok } }), row); await page.reload()
      for (const h of ['', 'check', 'history', 'plan', 'guide', 'guide/Tomato___Early_blight', 'result/w1', 'plant/w1', 'settings', 'weather', 'explore/Tomato']) { await page.goto(`${url}#/${h}`); await page.waitForTimeout(h.startsWith('explore') ? 1200 : 250); await look(h || 'home') }
      await page.goto(`${url}#/check`); await crop(page, 2); await page.getByTestId('gallery').setInputFiles(leaf('Tomato___Early_blight.webp')); await page.locator('.frame canvas').waitFor(); await page.waitForTimeout(400); await look('framing'); ok(`${lang}: no word cut, no clipped or touching button`, !found.length, `${found.length}: ${found.slice(0, 90).join(' | ')}`); await ctx.close() }
  }
for (const lang of ['en', 'hi', 'te', 'ta', 'kn']) tests[`words-${lang}`] = () => words(lang)

/** The whole way with real field photos: choose crop, photo, check, answer, comparison, follow-up. One group for each language: flow-en, flow-hi ... */
for (const lang of ['en', 'hi', 'te', 'ta', 'kn']) tests[`flow-${lang}`] = async () => {
  const dir = process.env.PARITY_DIR ?? join(here, '..', '..', '..', 'field-data', 'cache', 'parity'); if (!existsSync(dir)) return console.log('SKIP flow: field photos not here')
  const { ctx, page } = await open({ width: 360, height: 720 }, lang, 'check', '', { reducedMotion: 'reduce' }), seen = {}
  for (const [n, c, file] of [['disease', 'Tomato', '155.png'], ['likely', 'Tomato', '195.png'], ['healthy', 'Grape', '227.png'], ['unsure', 'Tomato', '189.png'], ['wrong-crop', 'Tomato', '2579.png']]) {
    await page.goto(`${url}#/check`); await page.locator(`.crop[data-crop="${c}"]`).click(); await page.getByTestId('gallery').setInputFiles(join(dir, file)); await page.locator('.frame canvas').waitFor(); await page.waitForTimeout(400); if (n === 'disease') { ok(`${lang}: zoom and check button in view`, await page.evaluate(() => { const d = document.querySelector('.fit .dock').getBoundingClientRect(); return document.querySelector('.fit .zoom').getBoundingClientRect().bottom <= d.top + 1 && d.bottom <= innerHeight + 1 })); await shot(page, `flow-${lang}-fit`) }
    const mine = await page.locator('.frame canvas').evaluate((e) => { const x = document.createElement('canvas'); x.width = x.height = 16; const y = x.getContext('2d'); y.imageSmoothingQuality = 'high'; y.drawImage(e, 0, 0, 16, 16); return [...x.getContext('2d').getImageData(0, 0, 16, 16).data] }); await page.locator('.fit .go').click(); await page.locator('.result, .fit .alert').first().waitFor({ timeout: 60000 }); if (await page.locator('.fit .alert').count()) { await page.locator('.fit .alert .text').click(); await page.locator('.result').waitFor({ timeout: 60000 }) }
    const r = await page.evaluate(async (a) => { const i = document.querySelector('.look img'); await i.decode(); const x = document.createElement('canvas'); x.width = x.height = 16; const g = x.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(i, 0, 0, 16, 16); const b = [...g.getImageData(0, 0, 16, 16).data], e = document.querySelector('.tabs').getBoundingClientRect().top; const c = await new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { const q = o.result.transaction('checks').objectStore('checks').getAll(); q.onsuccess = () => ok(q.result.sort((m, n) => n.at - m.at)[0]) } }); return { diff: a.reduce((s, v, k) => s + Math.abs(v - b[k]), 0) / a.length, status: c.status, crop: c.crop, top: c.ranked[0].id, fits: document.documentElement.scrollWidth <= innerWidth, first: [...document.querySelectorAll('.verdict h1, .verdict .urgent, .tools button')].every((k) => k.getBoundingClientRect().bottom <= e) } }, mine)
    seen[n] = `${r.status} ${r.top}`; ok(`${lang} ${n}: the farmer's own photo, crop and answer in view`, r.diff < 6 && r.crop === c && r.fits && r.first, `${seen[n]} photo gap ${r.diff.toFixed(1)}`); await shot(page, `flow-${lang}-${n}`); if (n === 'disease') await shot(page, `flow-${lang}-disease-all`, true)
    if (n === 'disease' || n === 'unsure') { await page.locator('.tools button').nth(1).click(); await page.locator('.zoomer').waitFor(); await page.waitForTimeout(200); ok(`${lang} ${n}: comparison fits`, await page.evaluate(() => { const d = document.querySelector('.zoomer'), u = d.querySelector('.under'); return d.scrollWidth <= innerWidth && u.getBoundingClientRect().bottom <= innerHeight + 1 && [...d.querySelectorAll('.pane')].every((p) => p.clientHeight > 130) && [...d.querySelectorAll('.seg button')].every((b) => b.scrollWidth <= b.clientWidth + 1) })); await shot(page, `flow-${lang}-${n}-compare`); if (n === 'disease') { await page.locator('.zoomer .seg button').nth(3).click(); await shot(page, `flow-${lang}-focus`) } await page.keyboard.press('Escape') }
  }
  await ctx.close()
}
try { for (const [n, f] of Object.entries(tests)) if (!only || only.split(',').includes(n)) { console.log(`-- ${n}`); try { await f() } catch (e) { ok(n, false, e.message.split('\n').slice(0, 5).join(' ').slice(0, 400)) } } }
finally { await browser.close(); await server.close?.(); server.httpServer.close() }
console.log(failed ? `${failed} failed` : 'all passed'); process.exit(failed ? 1 : 0)
