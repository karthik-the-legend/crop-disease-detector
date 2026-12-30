// Still pictures of the 3D plants and leaves (src/lib/botany.ts) -> public/botany.
// node scripts/plants.mjs ["crop|crop" or all] [folder: only draw there, for a look]
import { mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import sharp from 'sharp'
import { createServer } from 'vite'

const root = fileURLToPath(new URL('../', import.meta.url)), look = process.argv[3], out = look ? `${look}/` : `${root}public/botany/`, only = process.argv[2] && process.argv[2] !== 'all' ? process.argv[2].split('|') : null
mkdirSync(out, { recursive: true })
const server = await createServer({ root, configFile: false, server: { port: 5240 + process.pid % 40, hmr: false, watch: null }, logLevel: 'error', optimizeDeps: { noDiscovery: true } }); await server.listen()
const b = await chromium.launch({ channel: 'msedge' }), page = await b.newPage(); page.on('console', (m) => /error|warn/i.test(m.type()) && console.log(m.text())); page.on('pageerror', (e) => console.log(e.message))
await page.route('**/blank', (r) => r.fulfill({ contentType: 'text/html', body: '<!doctype html><body></body>' })); await page.goto(`${server.resolvedUrls.local[0]}blank`)
const crops = await page.evaluate(async () => (await import('/src/lib/botany.ts')).CROPS_3D)
for (const crop of crops) if (!only || only.includes(crop)) for (const leaf of [false, true]) {
  const [png, tri, mb, ms] = await page.evaluate(async ([crop, leaf, px]) => {
    const { plant3d } = await import('/src/lib/botany.ts'), c = document.createElement('canvas'); c.width = c.height = px
    const p = plant3d(c, true); if (!p) return []; const t = performance.now(); p.show(crop, leaf); const d = performance.now() - t; p.view.yaw = leaf ? 0 : -.35; p.draw(0, 0); const u = c.toDataURL().split(',')[1], n = [p.triangles, p.bytes / 1e6]; p.end(); return [u, ...n, d]
  }, [crop, leaf, look ? 1000 : 1400])
  if (!png) { console.log(crop, 'no picture'); continue }
  const im = sharp(Buffer.from(png, 'base64')).resize(640, 640, { kernel: 'mitchell' }), name = `${crop.replace(/[^A-Za-z]/g, '')}${leaf ? '-leaf' : ''}`, file = await im.clone().webp({ quality: 82, alphaQuality: 88 }).toBuffer(); writeFileSync(`${out}${name}.webp`, file)
  if (!leaf) await sharp(await im.png().toBuffer()).trim().resize(240, 220, { fit: 'contain', background: { r: 0, g: 0, b: 0, alpha: 0 } }).webp({ quality: 82 }).toFile(`${out}${name}-small.webp`)
  console.log(name, tri, 'triangles', mb.toFixed(1), 'MB', Math.round(ms), 'ms to build', Math.round(file.length / 1024), 'KB')
}
await b.close(); await server.close(); process.exit(0)
