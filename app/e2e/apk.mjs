// Runs the web files packed inside an APK, in a desktop browser, with no internet.   node e2e/apk.mjs <file.apk>
// In a browser the app asks its own address for /health; on Android adviceAvailable() stops before that, so exactly that address is let through.
// This proves the APK holds the right files and that they work. It is NOT a test on an Android phone.
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { createServer } from 'node:http'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
const app = fileURLToPath(new URL('../', import.meta.url)), out = mkdtempSync(join(tmpdir(), 'cdd-apk-')), root = join(out, 'assets/public'), sha = (f) => createHash('sha256').update(readFileSync(f)).digest('hex')
let bad = 0; const ok = (n, v, x = '') => { if (!v) bad++; console.log(v ? 'PASS' : 'FAIL', n, x) }
execFileSync(`${process.env.SystemRoot}\\System32\\tar.exe`, ['-xf', process.argv[2], '-C', out, 'assets/public'])
for (const f of ['model/leaf.onnx', 'model/meta.json']) ok(`${f} in the APK is the unchanged file`, existsSync(join(root, f)) && sha(join(root, f)) === sha(join(app, 'public', f)))
const T = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.woff2': 'font/woff2' }
const s = createServer((q, r) => { let p = join(root, decodeURIComponent(new URL(q.url, 'http://x').pathname)); if (p.endsWith('\\') || p.endsWith('/')) p += 'index.html'; if (!p.startsWith(root) || !existsSync(p)) return r.writeHead(404).end(); r.writeHead(200, { 'content-type': T[extname(p)] ?? 'application/octet-stream' }).end(readFileSync(p)) }).listen(0), url = `http://localhost:${s.address().port}/`
const b = await chromium.launch({ channel: 'msedge' }), WANT = { en: 'Late blight', hi: 'पछेती झुलसा', te: 'లేట్ బ్లైట్', ta: 'பின் இலைக்கருகல்', kn: 'ತಡವಾದ ಅಂಗಮಾರಿ' }
for (const [lang, name] of Object.entries(WANT)) {
  const ctx = await b.newContext({ viewport: { width: 360, height: 740 } }), page = await ctx.newPage(), wrong = []; page.on('pageerror', (e) => wrong.push(e.message)); page.on('response', (r) => { if (r.status() >= 400 && r.url() !== `${url}health`) wrong.push(r.url()) }); page.on('request', (r) => { if (!/^(blob|data):/.test(r.url()) && !r.url().startsWith(url)) wrong.push(`outside: ${r.url()}`) })
  await page.addInitScript((l) => { localStorage.setItem('lang', l); localStorage.setItem('crop', 'Tomato') }, lang); await page.goto(`${url}#/check`); await page.locator('.crops').last().waitFor(); await page.getByTestId('gallery').setInputFiles(join(app, 'public/ref/Tomato___Late_blight.webp')); await page.locator('.frame canvas').waitFor(); await page.locator('.fit .go').click(); await page.locator('.result').waitFor({ timeout: 40000 })
  const h = await page.locator('.verdict h1').innerText(); ok(`${lang}: the packed app checks a leaf and names it`, h.includes(name) && !wrong.length, `${h} ${wrong.join(' ')}`); await ctx.close()
}
await b.close(); s.close(); rmSync(out, { recursive: true, force: true }); process.exit(bad ? 1 : 0)
