// How smooth the built app feels.   node e2e/lag.mjs [dist folder] [cpu slowdown]
// "frozen" = time the screen could not answer a finger (tasks over 50 ms, the part beyond 50). A slowed computer, for comparing versions; not a phone.
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
const root = fileURLToPath(new URL('../', import.meta.url)), dist = process.argv[2] ?? `${root}dist`, rate = +(process.argv[3] ?? 6)
const server = await preview({ root, build: { outDir: dist }, preview: { port: 5270, strictPort: false }, logLevel: 'error' }), url = server.resolvedUrls.local[0], out = {}
const b = await chromium.launch({ channel: 'msedge', args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] })
const open = async (at) => { const ctx = await b.newContext({ viewport: { width: 360, height: 740 }, deviceScaleFactor: 2, hasTouch: true, serviceWorkers: 'block', permissions: ['camera'] }), page = await ctx.newPage(), cdp = await ctx.newCDPSession(page)
  await cdp.send('Emulation.setCPUThrottlingRate', { rate })
  await page.addInitScript(() => { localStorage.setItem('lang', 'en'); localStorage.setItem('crop', 'Tomato'); localStorage.setItem('tips', '1'); window.long = []; new PerformanceObserver((l) => l.getEntries().forEach((e) => window.long.push(Math.round(e.duration)))).observe({ type: 'longtask', buffered: true }) })
  await page.goto(`${url}#/${at}`); return { ctx, page } }
const reset = (p) => p.evaluate(() => { window.long = [] }), frozen = (p) => p.evaluate(() => ({ frozen: window.long.reduce((n, d) => n + d - 50, 0), worst: Math.max(0, ...window.long) }))
{ const { ctx, page: p } = await open(''); await p.locator('.home').waitFor(); await p.waitForTimeout(9000); out['Home, first 9 s'] = await frozen(p)
  const taps = []; await reset(p)
  for (const h of ['history', 'plan', 'check', '', 'history', '']) { taps.push(await p.evaluate((h) => new Promise((ok) => { const a = document.querySelector(`.tabs a[href="#/${h}"]`), t = performance.now(); const seen = () => a.getAttribute('aria-current') === 'page' ? requestAnimationFrame(() => setTimeout(() => ok(Math.round(performance.now() - t)))) : requestAnimationFrame(seen); a.click(); seen() }), h)); await p.waitForTimeout(1200) }
  await p.waitForTimeout(3500); out['tab taps, ms until the new screen shows'] = taps; out['during those taps'] = await frozen(p); await ctx.close() }
{ const { ctx, page: p } = await open('check'); await p.locator('.crops').last().waitFor()
  const big = await p.evaluate(async () => { const c = document.createElement('canvas'); c.width = 4000; c.height = 3000; const x = c.getContext('2d'); for (let i = 0; i < 400; i++) { x.fillStyle = `hsl(${60 + i % 90} 60% ${20 + i % 50}%)`; x.fillRect(Math.random() * 4000, Math.random() * 3000, 500, 300) } return c.toDataURL('image/jpeg', .9).split(',')[1] })
  await p.getByTestId('gallery').setInputFiles({ name: 'a.jpg', mimeType: 'image/jpeg', buffer: Buffer.from(big, 'base64') }); await p.locator('.frame canvas').waitFor(); await p.waitForTimeout(2500); await reset(p)
  const box = await p.locator('.frame canvas').boundingBox(); await p.evaluate(() => { window.gaps = []; let l = performance.now(); const f = (n) => { window.gaps.push(n - l); l = n; requestAnimationFrame(f) }; requestAnimationFrame(f) })
  await p.locator('.zoom input').fill('2'); await p.mouse.move(box.x + 40, box.y + 60); await p.mouse.down(); for (let i = 0; i < 60; i++) await p.mouse.move(box.x + 40 + i * 4, box.y + 60 + i * 2); await p.mouse.up()
  const g = await p.evaluate(() => window.gaps.slice(2).sort((a, b) => a - b)); out['dragging a 12 MP photo'] = { 'frames over 34 ms, %': Math.round(g.filter((x) => x > 34).length / g.length * 100), 'worst frame ms': Math.round(g.at(-1)), ...await frozen(p) }; await ctx.close() }
{ const { ctx, page: p } = await open('check/camera'); await p.locator('.snap:enabled').waitFor({ timeout: 40000 }); await p.waitForTimeout(3000); await reset(p); await p.waitForTimeout(6000); out['live camera, 6 s'] = await frozen(p); await ctx.close() }
{ const { ctx, page: p } = await open('explore/Tomato'); await p.locator('.turn .live').waitFor({ timeout: 40000 }); await p.waitForTimeout(1500); out['opening the 3D plant'] = await frozen(p); await ctx.close() }
console.log(JSON.stringify(out, null, 1)); await b.close(); server.httpServer.close(); process.exit(0)
