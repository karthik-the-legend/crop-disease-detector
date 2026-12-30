// Checks the website: `npm run site`, then `node e2e/site.mjs [layout|use|speed|app]`.
import { createServer } from 'node:http'
import { existsSync, mkdirSync, readFileSync, statSync } from 'node:fs'
import { extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'
import { chromium } from 'playwright-core'
import { AxeBuilder } from '@axe-core/playwright'
const root = fileURLToPath(new URL('../../site/dist/', import.meta.url)), shots = fileURLToPath(new URL('./shots/site/', import.meta.url)), only = process.argv[2]
mkdirSync(shots, { recursive: true })
const TYPE = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.avif': 'image/avif', '.woff2': 'font/woff2', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png' }
const server = createServer((q, r) => {
  let p = join(root, decodeURIComponent(new URL(q.url, 'http://x').pathname)); if (existsSync(p) && statSync(p).isDirectory()) p = join(p, 'index.html')
  if (!p.startsWith(root) || !existsSync(p)) return r.writeHead(404).end()
  const e = extname(p), h = { 'content-type': TYPE[e] ?? 'application/octet-stream' }; let b = readFileSync(p)
  if (/html|css|js|svg/.test(e)) { b = gzipSync(b); h['content-encoding'] = 'gzip' }
  r.writeHead(200, h).end(b)
}).listen(0)
const base = `http://localhost:${server.address().port}/`, at = (l, p = '') => base + (l === 'en' ? '' : `${l}/`) + (p && `${p}/`), PAGES = ['', 'how', 'crops', 'accuracy', 'help', 'get']
let bad = 0
const check = (ok, name, extra = '') => { if (!ok) bad++; console.log(ok ? 'PASS' : 'FAIL', name, extra) }
const browser = await chromium.launch({ channel: 'msedge' })
const groups = {
  async layout() {
    for (const lang of (process.argv[3] ?? 'en,hi,ta,te,kn').split(',')) for (const width of [360, 820, 1440]) {
      const ctx = await browser.newContext({ viewport: { width, height: width === 360 ? 740 : 900 }, serviceWorkers: 'block' }), page = await ctx.newPage(); let errors = []
      page.on('pageerror', (e) => errors.push(e.message)); page.on('response', (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`))
      for (const p of PAGES) {
        const n = `${lang} ${width} ${p || 'home'}`, wrong = []; errors = []
        await page.goto(at(lang, p), { waitUntil: 'load' }); await page.evaluate(() => document.fonts.ready); await page.waitForTimeout(80)
        await page.screenshot({ path: `${shots}${lang}-${width}-${p || 'home'}.png` })
        wrong.push(...await page.evaluate(() => {
          const bad = [], seen = (e) => e.getClientRects().length && e.getBoundingClientRect().width > 1
          if (document.documentElement.scrollWidth > innerWidth) bad.push(`page is ${document.documentElement.scrollWidth} wide`)
          for (const e of document.querySelectorAll('.nav *, main *, footer *, .tabs *')) { if (!seen(e) || e.closest('.scroll, .drop ul, svg, picture, .shots, .bloom')) continue; const r = e.getBoundingClientRect(); if (r.right > innerWidth + 1 || r.left < -1 || e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).display !== 'inline') bad.push(`cut off: ${e.className || e.tagName} ${e.textContent.slice(0, 20)}`) }
          for (const e of document.querySelectorAll('main h1, main h2, main p, main b, main small, main dt, main dd, main td, main th')) if (seen(e)) { const g = document.createRange(); g.selectNodeContents(e); const box = e.parentElement.getBoundingClientRect(); if ([...g.getClientRects()].some((r) => r.right > box.right + 1)) bad.push(`text leaves its column: ${e.textContent.slice(0, 20)}`) }
          const tabs = [...document.querySelectorAll('.tabs span')].filter(seen).map((e) => e.getBoundingClientRect()); tabs.forEach((r, i) => { if (i && r.left < tabs[i - 1].right + 2) bad.push('tab labels touch') })
          for (const e of document.querySelectorAll('a, summary')) if (seen(e) && e.className !== 'skip') { const r = e.getBoundingClientRect(); if (r.height < 47.5 || r.width < 44) bad.push(`small target: ${e.textContent.trim().slice(0, 20)} ${Math.round(r.width)}x${Math.round(r.height)}`) }
          for (const e of document.querySelectorAll('main p, main li, main td, main dd')) if (seen(e) && !e.closest('.small, .facts') && parseFloat(getComputedStyle(e).fontSize) < 16.9) bad.push(`small text: ${e.textContent.slice(0, 20)}`)
          if (document.querySelectorAll('h1').length !== 1) bad.push('not one h1'); return bad
        }))
        await page.locator('.lang summary').click(); if (!await page.evaluate(() => { const r = document.querySelector('.lang ul').getBoundingClientRect(); return r.left >= 0 && r.right <= innerWidth })) wrong.push('language list leaves the screen')
        await page.keyboard.press('Escape')
        // The bar at the bottom always covers something at the fold; a target counts as covered only if scrolling cannot free it.
        await page.evaluate(() => { document.querySelector('.tabs').style.position = 'static' })
        const axe = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice']).analyze()
        wrong.push(...axe.violations.map((v) => `${v.id} x${v.nodes.length} ${v.nodes[0].target} ${v.nodes[0].failureSummary?.split('\n')[1]}`), ...errors)
        check(!wrong.length, n, [...new Set(wrong)].slice(0, 6).join(' | '))
        if (width !== 820) { await page.evaluate(() => { for (const i of document.images) i.loading = 'eager'; document.querySelector('.nav').style.position = 'static'; document.querySelector('.tabs').style.position = 'static'; document.activeElement.blur() }); await page.waitForTimeout(150); await page.screenshot({ path: `${shots}${lang}-${width}-${p || 'home'}-full.png`, fullPage: true }) }
      }
      await ctx.close()
    }
  },
  async use() {
    const ctx = await browser.newContext({ viewport: { width: 360, height: 740 } }), page = await ctx.newPage()
    await page.goto(base, { waitUntil: 'load' }); await page.locator('.lang summary').click(); await page.locator('.lang a[lang=ta]').click(); await page.waitForURL('**/ta/')
    check(await page.evaluate(() => document.documentElement.lang) === 'ta', 'switching to Tamil opens the Tamil page')
    await page.goto(base); await page.waitForURL('**/ta/'); check(true, 'the plain address remembers Tamil')
    await page.locator('.lang summary').click(); await page.keyboard.press('Escape'); check(!await page.locator('.lang').evaluate((d) => d.open), 'Escape closes the menu')
    check(await page.locator('.call').getAttribute('href') === 'tel:18001801551', 'the call button dials the Kisan Call Centre')
    await page.locator('.tabs a').nth(4).click(); await page.waitForURL('**/ta/help/'); check(await page.locator('.call').isVisible() && await page.locator('.tabs [aria-current]').count() === 1, 'the Help tab opens the help page in the same language')
    await page.locator('.lang summary').click(); await page.locator('.lang a[lang=te]').click(); await page.waitForURL('**/te/help/'); check(true, 'changing language stays on the same page')
    await page.waitForFunction(async () => { const k = (await caches.keys())[0]; return k && (await (await caches.open(k)).keys()).filter((r) => r.url.includes('/te/')).length >= 5 }); await ctx.setOffline(true)
    for (const [i, p] of ['', 'how/', 'crops/', 'accuracy/'].entries()) { await page.locator('.tabs a').nth(i).click(); await page.waitForURL(`**/te/${p}`); check(await page.evaluate(() => document.documentElement.lang === 'te' && !!document.querySelector('h1')) && await page.locator('.tabs a').nth(i).getAttribute('aria-current') === 'page', `offline: the ${p || 'home'} tab opens`) }
    await page.screenshot({ path: `${shots}offline.png` })
    await ctx.close()
    { const c = await browser.newContext({ viewport: { width: 1440, height: 900 }, serviceWorkers: 'block' }), p = await c.newPage(); await p.goto(at('en', 'crops')); await p.locator('.find input').fill('blast'); check(await p.locator('[data-find]:visible').count() === 1, 'crop search finds a disease'); await p.locator('.find input').fill('zzz'); check(await p.locator('.none').isVisible(), 'and says when nothing is found')
      check((await p.locator('.crops .pill').first().getAttribute('href')).endsWith('app/#/check/Rice'), 'each crop opens the app with that crop'); await p.goto(at('en', 'how')); await p.locator('.walk button').nth(2).click(); check(await p.locator('.walk li').nth(2).locator('.phone').isVisible() && !await p.locator('.walk li').first().locator('.phone').isVisible(), 'a step shows its own screen')
      await p.goto(base); await p.waitForTimeout(3500); check(await p.locator('.bloom img').evaluate((i) => i.naturalWidth > 0), 'the plant on the first page is there', await p.locator('.bloom.live').count() ? '(3D)' : '(still picture)'); await c.close()
      for (const [w, h] of [[320, 568], [1920, 1080]]) { const d = await browser.newContext({ viewport: { width: w, height: h }, colorScheme: 'dark', serviceWorkers: 'block' }), q = await d.newPage(), wide = []; for (const l of ['en', 'ta']) for (const s of PAGES) { await q.goto(at(l, s)); if (await q.evaluate(() => document.documentElement.scrollWidth > innerWidth)) wide.push(`${l} ${s}`) } check(!wide.length, `every page fits ${w}, dark`, wide.join(', ')); await d.close() } }
    let linked = 0; const links = new Set(); const c2 = await browser.newContext({ serviceWorkers: 'block' }), p2 = await c2.newPage()
    for (const l of ['en', 'hi', 'te', 'ta', 'kn']) for (const q of PAGES) { await p2.goto(at(l, q)); for (const h of await p2.locator('a[href]').evaluateAll((a) => a.map((x) => x.href))) links.add(h) }
    for (const h of links) if (h.startsWith(base) && !h.includes('#')) { const r = await p2.request.head(h); linked++; if (!r.ok()) check(/app\/$|\.apk$/.test(h) && !existsSync(`${root}app`), `link ${h}`, 'app not included in a quick build') }
    check(linked > 30, `${linked} inside links tried`); await c2.close()
  },
  async speed() {
    for (const lang of ['en', 'hi', 'ta']) {
      const ctx = await browser.newContext({ viewport: { width: 360, height: 740 }, deviceScaleFactor: 2, serviceWorkers: 'block' }), page = await ctx.newPage(), cdp = await ctx.newCDPSession(page)
      await cdp.send('Network.enable'); await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 400, downloadThroughput: 50000, uploadThroughput: 50000 }); if (process.env.CPU) await cdp.send('Emulation.setCPUThrottlingRate', { rate: +process.env.CPU })   // CPU=4 copies a slow phone; only fair on an idle PC
      let bytes = 0; cdp.on('Network.loadingFinished', (e) => { bytes += e.encodedDataLength })
      await page.addInitScript(() => { window.seen = []; new PerformanceObserver((l) => { for (const e of l.getEntries()) window.seen.push([Math.round(e.startTime), e.element?.tagName]) }).observe({ type: 'largest-contentful-paint', buffered: true }) })
      await page.goto(at(lang), { waitUntil: 'commit' }); await page.waitForTimeout(6500); const seen = await page.evaluate(() => window.seen)
      check(seen.at(-1)[0] <= 2500, `${lang}: first screen under 2.5 s on slow 3G`, JSON.stringify(seen))
      const cls = await page.evaluate(() => new Promise((ok) => { let v = 0; new PerformanceObserver((l) => { for (const e of l.getEntries()) v += e.value }).observe({ type: 'layout-shift', buffered: true }); setTimeout(() => ok(v), 200) })); check(cls < .1, `${lang}: the page does not jump`, cls.toFixed(3))
      await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 })
      for (let y = 0; y < 9000; y += 600) { await page.evaluate((v) => scrollTo({ top: v, behavior: 'instant' }), y); await page.waitForTimeout(60) } await page.waitForLoadState('networkidle')
      check(bytes < 1.5e6, `${lang}: whole page under 1.5 MB`, `${Math.round(bytes / 1024)} KB`); await ctx.close()
    }
  },
  async app() {
    const ctx = await browser.newContext({ viewport: { width: 360, height: 740 } }), page = await ctx.newPage()
    await page.goto(at('hi')); await page.locator('.lang summary').click(); await page.locator('.lang a[lang=en]').click(); await page.waitForURL(base); await page.locator('.hero a.deep').click(); await page.locator('.hero .go').click(); await page.locator('.crops:last-of-type .crop[data-crop]').first().waitFor()
    check(await page.locator('.crop[data-crop]').count() === 13, 'the app opens in the language chosen on the website')
    await page.evaluate(() => navigator.serviceWorker.ready); await page.waitForTimeout(2500); await ctx.setOffline(true); await page.goto(`${base}app/#/check`); await page.reload(); await page.locator('.crop[data-crop=Tomato]').click()
    await page.getByTestId('gallery').setInputFiles(join(root, 'app/ref/Tomato___Late_blight.webp')); await page.locator('.frame canvas').waitFor(); await page.locator('.fit .go').click(); await page.locator('.result').waitFor({ timeout: 45000 })
    check((await page.locator('.verdict h1').textContent()).includes('Late blight'), 'the app on the website checks a leaf offline'); await ctx.close()
  },
}
for (const [n, f] of Object.entries(groups)) if (!only || only.split(',').includes(n)) { console.log(`-- ${n}`); try { await f() } catch (e) { check(false, n, e.message.split('\n')[0]) } }
await browser.close(); server.close(); console.log(bad ? `${bad} failed` : 'all passed'); process.exitCode = bad ? 1 : 0
