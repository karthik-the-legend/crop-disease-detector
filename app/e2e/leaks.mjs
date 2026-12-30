// The page picks the photo itself: Playwright's setInputFiles keeps every file box alive and looks like a leak.
// Does the app hold on to memory? Checks a leaf and opens the 3D plant again and again, and compares early with late.   node e2e/leaks.mjs [rounds]
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import sharp from 'sharp'
import { preview } from 'vite'
const root = fileURLToPath(new URL('../', import.meta.url)), rounds = +(process.argv[2] ?? 10), s = await preview({ root, preview: { port: 5330, strictPort: false }, logLevel: 'error' }), url = s.resolvedUrls.local[0], b = await chromium.launch({ channel: 'msedge' })
const page = await (await b.newContext({ viewport: { width: 375, height: 760 }, serviceWorkers: 'block' })).newPage(), cdp = await page.context().newCDPSession(page), big = await sharp(`${root}public/ref/Tomato___Early_blight.webp`).resize(3000, 4000, { fit: 'cover' }).jpeg().toBuffer()
await page.addInitScript(() => { localStorage.setItem('lang', 'en'); localStorage.setItem('crop', 'Tomato'); window.open_ = 0; const c = window.createImageBitmap; window.createImageBitmap = async (...a) => { const i = await c(...a), x = i.close.bind(i); window.open_++; i.close = () => { window.open_--; x() }; return i } }); await page.route('**/big.jpg', (r) => r.fulfill({ body: big, contentType: 'image/jpeg' })); await page.goto(url); await page.locator('.home').waitFor(); await cdp.send('HeapProfiler.enable'); await cdp.send('Performance.enable')
const size = async () => { await cdp.send('HeapProfiler.collectGarbage'); const m = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map((x) => [x.name, x.value])); return { heap: +(m.JSHeapUsedSize / 1e6).toFixed(1), nodes: m.Nodes, listeners: m.JSEventListeners, photos: await page.evaluate(() => window.open_) } }
const to = (h) => page.evaluate((x) => { location.hash = x }, h), log = []
for (let i = 1; i <= rounds; i++) {
  await to('/check'); await page.locator('.crops').last().waitFor(); await page.evaluate(async () => { const f = new File([await (await fetch('./big.jpg')).blob()], 'a.jpg', { type: 'image/jpeg' }), d = new DataTransfer(), i = document.querySelector('[data-testid=gallery]'); d.items.add(f); i.files = d.files; i.dispatchEvent(new Event('change', { bubbles: true })) }); await page.locator('.frame canvas').waitFor(); await page.locator('.fit .go').click(); await page.locator('.result, .fit .alert').first().waitFor({ timeout: 60000 })
  await to('/explore/Tomato'); await page.locator('.turn').waitFor(); await page.waitForTimeout(700); await to('/'); await page.locator('.home').waitFor(); await page.waitForTimeout(200); log.push(await size())
}
const a = log[1], z = log.at(-1), ok = z.photos === 0 && z.heap - a.heap < 12 && z.listeners <= a.listeners * 1.3 && z.nodes <= a.nodes * 1.5; console.log(`after round 2: ${JSON.stringify(a)}\nafter round ${rounds}: ${JSON.stringify(z)}`); console.log(ok ? 'PASS' : 'FAIL', `memory stays level over ${rounds} checks of a 12 megapixel photo and ${rounds} visits to the 3D plant`); await b.close(); process.exit(ok ? 0 : 1)
