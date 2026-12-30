// Speed and memory of a built app.   node e2e/speed.mjs [dist folder] [cpu slowdown, 4 = like a slow phone]
// A computer pretending to be a phone: good for comparing two versions, not a promise about a real phone.
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
const root = fileURLToPath(new URL('../', import.meta.url)), dist = process.argv[2] ?? `${root}dist`, rate = +(process.argv[3] ?? 4), leaf = (n) => `${root}public/ref/${n}.webp`
const server = await preview({ root, build: { outDir: dist }, preview: { port: 5260, strictPort: false }, logLevel: 'error' }), url = server.resolvedUrls.local[0]
const b = await chromium.launch({ channel: 'msedge', args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] }), mid = (a) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)], out = {}
const open = async (at) => { const ctx = await b.newContext({ viewport: { width: 360, height: 740 }, deviceScaleFactor: 2, serviceWorkers: 'block', permissions: ['camera'] }), page = await ctx.newPage(), cdp = await ctx.newCDPSession(page); await cdp.send('Emulation.setCPUThrottlingRate', { rate })
  await page.addInitScript(() => { localStorage.setItem('lang', 'en'); localStorage.setItem('crop', 'Tomato'); localStorage.setItem('tips', '1') }); const t = Date.now(); await page.goto(`${url}#/${at}`, { waitUntil: 'commit' }); return { ctx, page, t } }
{ const first = [], usable = []; let bytes = 0
  for (let i = 0; i < 5; i++) { const { ctx, page, t } = await open(''); await page.locator('.home').waitFor(); usable.push(Date.now() - t); await page.waitForTimeout(300); first.push(await page.evaluate(() => performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? 0)); if (!i) { await page.waitForTimeout(1500); bytes = await page.evaluate(() => performance.getEntriesByType('resource').filter((r) => !/model|ort-wasm|worker/.test(r.name)).reduce((n, r) => n + r.encodedBodySize, 0)) } await ctx.close() }
  out['first paint, ms'] = Math.round(mid(first)); out['Home ready, ms'] = mid(usable); out['files for Home without the model, KB'] = Math.round(bytes / 1024) }
{ const { ctx, page } = await open('check'), times = []
  for (const n of ['Late_blight', 'Early_blight', 'Leaf_Mold', 'healthy']) { await page.locator('.crop[data-crop=Tomato]').click(); await page.getByTestId('gallery').setInputFiles(leaf(`Tomato___${n}`)); await page.locator('.frame canvas').waitFor(); const t = Date.now(); await page.locator('.fit .go').click(); await page.locator('.result').waitFor({ timeout: 60000 }); times.push(Date.now() - t); await page.evaluate(() => { location.hash = '/check' }); await page.locator('.crops').last().waitFor() }
  out['first check, ms'] = times[0]; out['later checks, ms'] = mid(times.slice(1))
  const { processInfo } = await (await b.newBrowserCDPSession()).send('SystemInfo.getProcessInfo'), ids = processInfo.filter((p) => p.type === 'renderer').map((p) => p.id)
  out['peak memory of the app after 4 checks, MB'] = Math.round(Math.max(...execFileSync('powershell', ['-NoProfile', '-Command', `Get-Process -Id ${ids.join(',')} -ErrorAction SilentlyContinue | ForEach-Object { $_.PeakWorkingSet64 }; exit 0`]).toString().trim().split(/\s+/).map(Number)) / 1e6); await ctx.close() }
if (await fetch(`${url}botany/Rice.webp`).then((r) => r.ok && r.headers.get('content-type')?.includes('image'))) {
  const { ctx, page, t } = await open('check/camera'); await page.locator('.snap:enabled').waitFor(); out['live camera ready from a cold start, ms'] = Date.now() - t; await ctx.close()
  const three = await open('explore/Tomato'), { page: p } = three; await p.locator('.turn .live').waitFor({ timeout: 20000 }); out['3D plant ready, ms'] = Date.now() - three.t; const box = await p.locator('.turn').boundingBox()
  await p.evaluate(() => { window.gaps = []; let l = performance.now(); const f = (n) => { window.gaps.push(n - l); l = n; requestAnimationFrame(f) }; requestAnimationFrame(f) }); await p.mouse.move(box.x + 60, box.y + 100); await p.mouse.down(); await p.mouse.move(box.x + 280, box.y + 110, { steps: 60 }); await p.mouse.up()
  const g = await p.evaluate(() => window.gaps.slice(2)); out['3D while turning, frames a second'] = Math.round(1000 / mid(g)); out['drawn by'] = await p.evaluate(() => { const c = document.createElement('canvas').getContext('webgl'), e = c.getExtension('WEBGL_debug_renderer_info'); return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : '?' }); await three.ctx.close()
}
console.log(JSON.stringify(out, null, 1)); await b.close(); server.httpServer.close(); process.exit(0)
