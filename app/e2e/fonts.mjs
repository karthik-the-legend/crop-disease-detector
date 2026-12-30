// Draws every Indian-language string with every letter of the font and with the website's cut-down font (both cut by the same tool, so rounding is the same).
// One letter is broken on purpose each time, to prove that this would be seen.
import { readFileSync } from 'node:fs'
import { chromium } from 'playwright-core'
import sharp from 'sharp'
import subsetFont from 'subset-font'
const S = { hi: 'devanagari', te: 'telugu', ta: 'tamil', kn: 'kannada' }, b = await chromium.launch({ channel: 'msedge' }), p = await b.newPage({ viewport: { width: 640, height: 900 } }); let bad = 0
const uri = (f) => `data:font/woff2;base64,${f.toString('base64')}`, BLOCK = { hi: 0x900, te: 0xc00, ta: 0xb80, kn: 0xc80 }
const differ = (x, y) => x.length === y.length ? x.reduce((n, v, i) => n + (Math.abs(v - y[i]) > 60), 0) : Infinity
for (const [l, s] of Object.entries(S)) if (!process.argv[2] || process.argv[2].includes(l)) {
  const f = JSON.parse(readFileSync(`../site/lang/${l}.json`)), t = Object.values({ ...f.reviewed, ...f.needsReview }).map((x) => x.replace(/\{\w+\}/g, ''))
  const page = async (font, wt, texts = t) => { await p.setContent(`<style>@font-face{font-family:F;src:url(${uri(font)});font-weight:100 900}p{font:${wt} 26px F;margin:4px;width:600px}</style>${texts.map((x) => `<p>${x}</p>`).join('')}`); await p.evaluate(() => document.fonts.ready); return sharp(await p.screenshot({ fullPage: true })).greyscale().raw().toBuffer() }
  const every = Array.from({ length: 128 }, (_, i) => String.fromCodePoint(BLOCK[l] + i)).join('') + '\u200c\u200d\u25cc\u0964\u0965', small = readFileSync(`../site/dist/fonts/${s}.woff2`)
  const full = await subsetFont(readFileSync(`node_modules/@fontsource-variable/noto-sans-${s}/files/noto-sans-${s}-${s}-wght-normal.woff2`), every + t.join(''), { targetFormat: 'woff2', variationAxes: { wght: { min: 400, max: 700 } } })
  // A vowel sign or virama turned into nothing, in the shortest string that has one.
  const at = t.reduce((m, x, i) => /\p{M}/u.test(x) && (m < 0 || x.length < t[m].length) ? i : m, -1), broken = t.map((x, i) => i === at ? x.replace(/\p{M}/u, '') : x)
  for (const w of [400, 650]) {
    const x = await page(full, w), off = differ(x, await page(small, w)), caught = differ(x, await page(full, w, broken)), same = off === 0 && caught > 5
    if (!same) bad++; console.log(same ? 'PASS' : 'FAIL', `${l} ${w}: ${t.length} strings look the same in the small font`, `(${off} pixels differ; a broken letter gives ${caught})`) }
}
await b.close(); process.exitCode = bad ? 1 : 0
