// How heavy the 3D plants are, in a throttled phone-sized browser. This is a desktop measurement, not a phone.
// node e2e/plants-speed.mjs [cpu slowdown, default 4]
import { chromium } from 'playwright-core'
import { preview } from 'vite'
const slow = +(process.argv[2] ?? 4), s = await preview({ root: process.cwd(), preview: { port: 5310 }, logLevel: 'error' }), url = s.resolvedUrls.local[0], b = await chromium.launch({ channel: 'msedge' })
setTimeout(() => { console.log('stopped: over the time limit'); process.exit(1) }, 170000)
const p = await (await b.newContext({ viewport: { width: 375, height: 760 }, deviceScaleFactor: 2, serviceWorkers: 'block' })).newPage()
await p.route('**/blank', (r) => r.fulfill({ contentType: 'text/html', body: '<canvas style="width:340px;height:420px"></canvas>' })); await p.goto(`${url}blank`)
const src = (await (await fetch(url)).text(), await import('node:fs')).readdirSync('dist/assets').find((f) => /^botany.*js$/.test(f))
await (await p.context().newCDPSession(p)).send('Emulation.setCPUThrottlingRate', { rate: slow })
const out = await p.evaluate(async (m) => {
  const all = await import(m), make = Object.values(all).find((f) => typeof f === 'function' && /getContext/.test(String(f))), crops = Object.values(all).find(Array.isArray), c = document.querySelector('canvas'), t0 = performance.now(), q = make(c), first = performance.now() - t0, g = c.getContext('webgl'), dbg = g.getExtension('WEBGL_debug_renderer_info'), rows = []
  q.size(); for (const crop of crops) for (const leaf of [false, true]) { const a = performance.now(); q.show(crop, leaf); const build = performance.now() - a, px = new Uint8Array(4); q.draw(0, 1); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); const f = performance.now(); for (let i = 1; i <= 5; i++) { q.draw(i / 30, 1); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px) } rows.push([crop + (leaf ? ' leaf' : ''), q.triangles, +(q.bytes / 1e6).toFixed(1), Math.round(build), +((performance.now() - f) / 5).toFixed(1)]) }
  return { start: Math.round(first), gpu: dbg ? g.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : '?', rows }
}, `${url}assets/${src}`)
console.log(`${out.gpu}; processor slowed ${slow} times; start ${out.start} ms`); console.log('drawing | triangles | graphics memory MB | build ms | one frame ms'); for (const r of out.rows) console.log(r.join(' | '))
await b.close(); process.exit(0)
