// Makes every icon from the one logo drawing (public/icons/mark.svg).   node scripts/logo.mjs
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
const app = join(dirname(fileURLToPath(import.meta.url)), '..'), res = join(app, 'android/app/src/main/res')
const art = readFileSync(join(app, 'public/icons/mark.svg'), 'utf8').match(/<path fill[\s\S]*(?=<\/svg>)/)[0], BG = '#02360e'
const browser = await chromium.launch({ channel: 'msedge' }), page = await browser.newPage()
/** `scale`: how large the drawing is on its square; `edge`: corner radius of the tile, or null for no tile. */
async function png(file, w, h, { scale = 1, edge = 0, fill = BG } = {}) {
  const m = Math.min(w, h), s = m / 1254 * scale
  await page.setViewportSize({ width: w, height: h })
  await page.setContent(`<style>*{margin:0}svg{display:block}</style><svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">${edge === null ? '' : `<rect width="${w}" height="${h}" rx="${edge * m}" fill="${fill}"/>`}<g transform="translate(${w / 2} ${h / 2}) scale(${s}) translate(-650 -622)">${art}</g></svg>`)
  mkdirSync(dirname(file), { recursive: true }); await page.screenshot({ path: file, omitBackground: true })
}
const icons = join(app, 'public/icons')
await png(join(icons, '192.png'), 192, 192, { edge: .22 }); await png(join(icons, '512.png'), 512, 512, { edge: .22 }); await png(join(icons, 'maskable.png'), 512, 512, { scale: .92 })
for (const [d, k] of [['mdpi', 1], ['hdpi', 1.5], ['xhdpi', 2], ['xxhdpi', 3], ['xxxhdpi', 4]]) {
  const dir = join(res, `mipmap-${d}`)
  await png(join(dir, 'ic_launcher.png'), 48 * k, 48 * k, { edge: .2 }); await png(join(dir, 'ic_launcher_round.png'), 48 * k, 48 * k, { edge: .5, scale: .92 })
  await png(join(dir, 'ic_launcher_foreground.png'), 108 * k, 108 * k, { edge: null, scale: .68 })
}
const SPLASH = { drawable: [480, 320], 'land-mdpi': [480, 320], 'land-hdpi': [800, 480], 'land-xhdpi': [1280, 720], 'land-xxhdpi': [1600, 960], 'land-xxxhdpi': [1920, 1280], 'port-mdpi': [320, 480], 'port-hdpi': [480, 800], 'port-xhdpi': [720, 1280], 'port-xxhdpi': [960, 1600], 'port-xxxhdpi': [1280, 1920] }
for (const [d, [w, h]] of Object.entries(SPLASH)) await png(join(res, d === 'drawable' ? d : `drawable-${d}`, 'splash.png'), w, h, { scale: .56 })
if (process.argv[2]) await png(process.argv[2], 1024, 1024, { edge: 0 })
await browser.close()
