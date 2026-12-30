// Retakes every reference picture under the same name, for before-and-after comparison (docs/redesign-4.0).
//   node e2e/pictures.mjs en-light | en-dark | ta-light | hi-light,te-light,kn-light | computer | site-phone[:en+hi] | site-computer[:en+hi]
import { createServer } from 'node:http'
import { existsSync, mkdirSync, readFileSync, statSync } from 'node:fs'
import { extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
const root = fileURLToPath(new URL('../', import.meta.url)), out = `${root}e2e/shots/after/`, jobs = (process.argv[2] ?? '').split(',')
const NAME = { en: 'English', hi: 'Hindi', ta: 'Tamil', te: 'Telugu', kn: 'Kannada' }, b = await chromium.launch({ channel: 'msedge' })
const leaf = (n) => `${root}public/ref/${n}.webp`, pic = (n) => 'data:image/webp;base64,' + readFileSync(leaf(n)).toString('base64')
const pad = (n) => String(n).padStart(2, '0'), time = Array.from({ length: 72 }, (_, i) => `2026-07-0${1 + Math.floor(i / 24)}T${pad(i % 24)}:00`)
const forecast = { current: { time: '2026-07-01T06:20', wind_speed_10m: 6.4, temperature_2m: 29, relative_humidity_2m: 71 }, hourly: { time, precipitation: time.map((_, i) => i === 8 ? 2 : 0), precipitation_probability: time.map(() => 20), wind_speed_10m: time.map((_, i) => i === 9 || i === 15 ? 15 : 4), temperature_2m: time.map((_, i) => 24 + Math.round(8 * Math.sin((i % 24 - 8) / 24 * 6.28))) } }
const cam = Array.from({ length: 64 }, (_, i) => i === 28 ? 1 : i % 8 > 2 && i % 8 < 6 ? .4 : .05)
const BL = 'Cotton___Bacterial_blight', OK = 'Cotton___healthy', EB = 'Tomato___Early_blight', LB = 'Tomato___Late_blight', CU = 'Cotton___Leaf_curl_virus'
let count = 0, bad = 0
const fail = (...a) => { bad++; console.log('FAIL', ...a) }

/** Fills My checks with example checks. */
const fill = (page, rows) => page.evaluate(([cam, rows]) => new Promise((done) => { const o = indexedDB.open('crop-checks'); o.onupgradeneeded = () => o.result.createObjectStore('checks'); o.onsuccess = () => { const t = o.result.transaction('checks', 'readwrite'), s = t.objectStore('checks')
  rows.forEach(([id, top, photo, days, status, p = .9, other = 'Cotton___Leaf_curl_virus'], i) => s.put({ id, at: Date.now() - days * 864e5 - i, crop: top.split('___')[0], status, ranked: [{ id: top, p }, { id: other, p: .09 }], cam, photo, done: id === 'a' ? ['removeLeaves'] : [], prev: id === 'a' ? 'd' : undefined }, id)); t.oncomplete = done } }), [cam, rows])
const rows = [['a', BL, pic(BL), 0, 'sure'], ['b', OK, pic(OK), 1, 'sure'], ['c', OK, pic(OK), 2, 'sure'], ['d', BL, pic(BL), 4, 'likely'], ['e', OK, pic(OK), 5, 'sure'], ['f', EB, pic(EB), 6, 'sure', .9, LB]]

async function app(lang, theme, size = [390, 844], url) {
  const wide = size[0] > 900, deep = lang === 'en' && theme === 'light' && !wide, dir = `${out}app/${NAME[lang]}-${wide ? 'computer' : theme}/`; mkdirSync(dir, { recursive: true })
  const fresh = async (known) => {
    const ctx = await b.newContext({ viewport: { width: size[0], height: size[1] }, deviceScaleFactor: 1.5, hasTouch: !wide, serviceWorkers: 'block' }), page = await ctx.newPage()
    page.on('pageerror', (e) => fail(lang, e.message))
    await page.addInitScript(([l, t]) => { if (l && !localStorage.lang) localStorage.lang = l; if (!localStorage.theme) localStorage.theme = t }, [known && lang, theme])
    await page.route('**://api.open-meteo.com/**', (r) => r.fulfill({ json: forecast })); return { ctx, page }
  }
  const snap = async (page, n, wait = 650) => {
    await page.waitForTimeout(wait); await page.evaluate(() => document.fonts.ready); await page.screenshot({ path: `${dir}${n}.png` }); count++
    const [tall, over] = await page.evaluate(() => [document.documentElement.scrollHeight - innerHeight, document.documentElement.scrollWidth - innerWidth])
    if (over > 0) fail('WIDE', lang, theme, n)
    if (!wide && tall > 60) { const s = await page.addStyleTag({ content: '.tabs,.dock{position:static!important}' }); await page.screenshot({ path: `${dir}${n}-full-length.png`, fullPage: true }); await s.evaluate((e) => e.remove()); count++ }
  }
  const scene = async (name, f) => { try { await f() } catch (e) { fail(lang, theme, name, e.message.split('\n')[0]) } }
  const to = (page, h) => page.evaluate((h) => { location.hash = '/' + h }, h)

  if (wide) { const { ctx, page } = await fresh(true); await page.goto(url); await page.locator('.home').waitFor(); await fill(page, rows); await page.evaluate(() => { localStorage.crop = 'Cotton'; localStorage.recent = '["Cotton","Tomato"]' }); await page.reload()
    for (const [n, h] of [['01-home', ''], ['02-choose-crop', 'check'], ['03-result', 'result/a'], ['04-guide', 'guide'], ['05-settings', 'settings'], ['06-my-checks', 'history'], ['07-do-now', 'plan'], ['08-weather', 'weather'], ['09-plant-3d', 'explore/Cotton']]) await scene(n, async () => { if (h === 'weather') await page.evaluate(() => { localStorage.place = '{"name":"Guntur, Andhra Pradesh","lat":16.3,"lon":80.5}' }); await to(page, h); await snap(page, n, 1300) })
    return ctx.close() }

  { const { ctx, page } = await fresh(false)
    await scene('welcome', async () => { await page.goto(url); await page.locator(`.pick [lang=${lang}] button`).first().click(); await snap(page, '01-choose-language'); await page.locator('.welcome .go').click(); await page.locator('.hello .go').waitFor(); await snap(page, '02-hello', 1200); await page.locator('.hello .go').click(); await page.locator('.crops').last().waitFor(); await to(page, ''); await snap(page, '03-home-first-time', 1200) })
    if (deep) await scene('empty', async () => { await to(page, 'history'); await snap(page, '18-my-checks-empty'); await to(page, 'plan'); await snap(page, '20-do-now-empty'); await to(page, 'weather'); await snap(page, '22-weather-choose-place') })
    await ctx.close() }
  const { ctx, page } = await fresh(true); await page.goto(url); await page.locator('.home').waitFor(); await fill(page, rows); await page.reload()
  await scene('main', async () => {
    await snap(page, '04-home', 1300); await to(page, 'check'); await snap(page, '05-choose-crop'); await page.locator('.crop[data-crop=Cotton]').click(); await page.evaluate(() => scrollTo(0, 0)); await snap(page, '05b-choose-crop-cotton')
    await page.getByTestId('gallery').setInputFiles(leaf(CU)); await page.locator('.frame canvas').waitFor(); await snap(page, '08-fit-the-leaf')
    await page.locator('.fit .go').click(); await page.locator('.result').waitFor({ timeout: 60000 }); await snap(page, '11b-result-leaf-curl'); await page.locator('.steps').first().evaluate((e) => scrollTo(0, e.getBoundingClientRect().top + scrollY - 60)); await page.waitForTimeout(300); await page.screenshot({ path: `${dir}11c-result-steps.png` }); count++
    await to(page, 'result/a'); await snap(page, '11-result-sick'); await page.locator('.tools button').nth(1).click(); await snap(page, '12b-result-compare', 400); await page.locator('.zoomer .seg button').nth(3).click(); await snap(page, '12-result-where-it-looked', 400); await page.keyboard.press('Escape')
    await to(page, 'result/b'); await snap(page, '13-result-healthy'); await to(page, 'plant/d'); await snap(page, '19-one-plant')
    await to(page, 'history'); await snap(page, '17-my-checks'); await to(page, 'plan'); await snap(page, '21-do-now')
    await page.evaluate(() => { localStorage.place = '{"name":"Guntur, Andhra Pradesh","lat":16.3,"lon":80.5}' }); await to(page, 'weather'); await page.reload(); await page.locator('.advice').waitFor(); await snap(page, '23-weather')
    await to(page, 'guide'); await snap(page, '25-guide'); await to(page, 'guide/' + encodeURIComponent(BL)); await snap(page, '27-guide-disease'); await to(page, 'settings'); await snap(page, '28-settings'); await to(page, 'explore/Cotton'); await snap(page, '29-plant-3d', 1500) })
  if (deep) {
    await scene('early blight, rice', async () => { await to(page, 'result/f'); await snap(page, '11d-result-early-blight'); await to(page, 'guide/Rice___Blast'); await snap(page, '27b-guide-rice-blast') })
    await scene('tips', async () => { await page.evaluate(() => localStorage.removeItem('tips')); await to(page, 'check'); await page.locator('.dock .go').click(); await page.locator('.sheet').waitFor(); await snap(page, '07-photo-tips'); await page.keyboard.press('Escape') })
    await scene('dark photo', async () => {
      const png = await page.evaluate(async (src) => { const i = new Image(); i.src = src; await i.decode(); const c = document.createElement('canvas'); c.width = c.height = 480; const x = c.getContext('2d'); x.filter = 'brightness(.12)'; x.drawImage(i, 0, 0, 480, 480); return c.toDataURL().split(',')[1] }, pic(LB))
      await page.locator('.crop[data-crop=Tomato]').click(); await page.getByTestId('gallery').setInputFiles({ name: 'd.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') }); await page.locator('.fit .go').click(); await page.locator('.alert').waitFor(); await snap(page, '10-photo-refused'); await page.locator('.bar .icon').first().click() })
    await scene('many', async () => { await to(page, 'plan'); await page.waitForTimeout(400); await to(page, 'check'); await page.locator('.crop[data-crop=Tomato]').click(); await page.getByTestId('many').setInputFiles(['Late_blight', 'Early_blight', 'healthy', 'Leaf_Mold'].map((n) => leaf(`Tomato___${n}`))); await page.locator('.grid4 li').nth(3).waitFor(); await snap(page, '16a-many-choose'); await page.locator('.many .go').click(); await page.locator('.tally').first().waitFor({ timeout: 60000 }); await page.waitForTimeout(1500); await snap(page, '16-many-photos') })
    await scene('not sure', async () => { await fill(page, [['unsure', EB, pic(EB), 0, 'unsure', .34, LB], ['wrongCrop', EB, pic(EB), 0, 'wrongCrop', .34, LB]]); await to(page, 'result/unsure'); await snap(page, '14-result-not-sure'); await to(page, 'result/wrongCrop'); await snap(page, '14b-result-wrong-crop') })
    await scene('no weather', async () => { await page.unroute('**://api.open-meteo.com/**'); await page.route('**://api.open-meteo.com/**', (r) => r.abort()); await to(page, 'weather'); await page.reload(); await page.locator('.alert').first().waitFor({ timeout: 30000 }); await snap(page, '24b-weather-no-internet') })
  }
  await ctx.close()
}

async function website(phone, only) {
  const dist = fileURLToPath(new URL('../../site/dist/', import.meta.url)), T = { '.html': 'text/html', '.js': 'text/javascript', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.avif': 'image/avif', '.woff2': 'font/woff2', '.png': 'image/png' }
  const s = createServer((q, r) => { let p = join(dist, decodeURIComponent(new URL(q.url, 'http://x').pathname)); if (existsSync(p) && statSync(p).isDirectory()) p = join(p, 'index.html'); if (!existsSync(p)) return r.writeHead(404).end(); r.writeHead(200, { 'content-type': T[extname(p)] ?? 'application/octet-stream' }).end(readFileSync(p)) }).listen(0), base = `http://localhost:${s.address().port}/`
  for (const l of only ?? Object.keys(NAME)) {
    const dir = `${out}website/${phone ? 'phone' : 'computer'}/${NAME[l]}/`; mkdirSync(dir, { recursive: true })
    const ctx = await b.newContext({ viewport: phone ? { width: 390, height: 844 } : { width: 1440, height: 900 }, deviceScaleFactor: phone ? 1.5 : 1, serviceWorkers: 'block', reducedMotion: 'reduce', colorScheme: 'light' }), page = await ctx.newPage()
    for (const [p, name] of [['', '1-home'], ['how/', '2-how-to-use'], ['crops/', '3-crops'], ['accuracy/', '4-accuracy'], ['help/', '5-get-help'], ['get/', '6-get-the-app']]) {
      await page.goto(base + (l === 'en' ? '' : `${l}/`) + p, { waitUntil: 'load' }); if (await page.evaluate(() => document.documentElement.lang) !== l) fail('language', l, p)
      await page.evaluate(async () => { await document.fonts.ready; for (const i of document.images) i.loading = 'eager'; await Promise.all([...document.images].filter((i) => i.getClientRects().length).map((i) => i.decode().catch(() => {}))) })
      await page.waitForTimeout(p || phone ? 100 : 1500)
      if (phone) { await page.screenshot({ path: `${dir}${name}.png` }); count++; await page.addStyleTag({ content: '.nav,.tabs{position:static!important}' }) } else await page.addStyleTag({ content: '.nav{position:static!important}' })
      await page.screenshot({ path: `${dir}${name}${phone ? '-full-length' : ''}.png`, fullPage: true }); count++
    }
    if (l === 'en') { await page.goto(base); await page.locator('.lang summary').click(); await page.waitForTimeout(200); await page.screenshot({ path: `${dir}7-language-menu.png` }); count++ }
    await ctx.close()
  }
  s.close()
}

const server = jobs.some((j) => !j.startsWith('site')) && await preview({ root, preview: { port: 5230, strictPort: false }, logLevel: 'error' })
for (const j of jobs) { const t = Date.now(); if (j.startsWith('site')) await website(j.startsWith('site-phone'), j.split(':')[1]?.split('+')); else if (j === 'computer') await app('en', 'light', [1440, 900], server.resolvedUrls.local[0]); else await app(...j.split('-'), undefined, server.resolvedUrls.local[0]); console.log(j, Math.round((Date.now() - t) / 1000), 's') }
console.log(count, 'pictures,', bad, 'problems'); await b.close(); process.exit(bad ? 1 : 0)
