// Draws every Indian-language string with the full font and with the website's cut-down font. Broken letters show up as different pixels (rounding stays far below the limit).
import { readFileSync } from 'node:fs'
import { chromium } from 'playwright-core'
import sharp from 'sharp'
const S = { hi: 'devanagari', te: 'telugu', ta: 'tamil', kn: 'kannada' }, b = await chromium.launch({ channel: 'msedge' }), p = await b.newPage({ viewport: { width: 640, height: 900 } }); let bad = 0
const uri = (f) => `data:font/woff2;base64,${readFileSync(f).toString('base64')}`
for (const [l, s] of Object.entries(S)) {
  const f = JSON.parse(readFileSync(`../site/lang/${l}.json`)), t = Object.entries({ ...f.reviewed, ...f.needsReview }).map(([k, x]) => [k, x.replace(/\{\w+\}/g, '')])
  const page = async (font, wt) => { await p.setContent(`<style>@font-face{font-family:F;src:url(${uri(font)});font-weight:100 800;font-stretch:75% 125%}p{font:${wt} 26px F;margin:4px;width:600px}</style>${t.map(([, x]) => `<p>${x}</p>`).join('')}`); await p.evaluate(() => document.fonts.ready); return p.screenshot({ fullPage: true }) }
  const full = `node_modules/@fontsource-variable/anek-${s}/files/anek-${s}-${s}-wdth-normal.woff2`
  for (const w of [400, 650]) {
    const [x, y] = await Promise.all([await page(full, w), await page(`../site/dist/fonts/${s}.woff2`, w)].map((i) => sharp(i).greyscale().raw().toBuffer())), off = x.length === y.length ? x.filter((v, i) => Math.abs(v - y[i]) > 110).length : -1, same = off >= 0 && off < 25
    if (!same) bad++; console.log(same ? 'PASS' : 'FAIL', `${l} ${w}: ${t.length} strings look the same in the small font`, same ? '' : `${off} pixels differ`) }
}
await b.close(); process.exitCode = bad ? 1 : 0
