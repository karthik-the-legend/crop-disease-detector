// Builds the website: site/ (sources) -> site/dist/ (upload this folder to any static host).
// Six pages in each of five languages, with one small font per script. Add --quick to skip the app and APK.
import { createHash } from 'node:crypto'
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import sharp from 'sharp'
import subsetFont from 'subset-font'
import { transformWithOxc } from 'vite'
import { CONDITIONS, CROPS, ONLY_HEALTHY, cropOf } from '../src/diseases.ts'
import { NEW } from '../src/strings-new.ts'
import { LANGS, S } from '../src/strings.ts'

const at = (p) => fileURLToPath(new URL(p, import.meta.url)), site = at('../../site/'), out = `${site}dist/`
const read = (p) => readFileSync(p, 'utf8'), json = (p) => JSON.parse(read(p)), quick = process.argv.includes('--quick')
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;')
const facts = json(`${site}facts.json`), model = json(at('../public/model/meta.json')), metrics = model.metrics

const PAGES = ['home', 'how', 'crops', 'accuracy', 'help', 'get'], TABS = PAGES.slice(0, 5)
const tested = json(at('../../training/results.json')).offered_crops
if (tested.right / tested.photos !== metrics.field && Math.abs(tested.right / tested.photos - metrics.field) > .001) throw new Error('training/results.json and the shipped model disagree about the accuracy. Run training/per_crop.py.')

rmSync(out, { recursive: true, force: true }); mkdirSync(`${out}fonts`, { recursive: true })
cpSync(`${site}img`, `${out}img`, { recursive: true, filter: (f) => !/[\\/]screens[\\/]/.test(f) }); cpSync(`${site}main.js`, `${out}main.js`)
mkdirSync(`${out}img/plants`, { recursive: true })
writeFileSync(`${out}plant.js`, (await transformWithOxc(read(at('../src/lib/botany.ts')), 'botany.ts')).code)

// Real app screens (e2e/site-shots.mjs), in two sizes and two formats.
const SIZES = [300, 520], SCREENS = [1, 2, 3, 4]; mkdirSync(`${out}img/screens`, { recursive: true })
const cache = at('../node_modules/.cache/site/'); mkdirSync(cache, { recursive: true })
for (const { code } of LANGS) await Promise.all(SCREENS.flatMap((n) => SIZES.flatMap((w) => {
  // Compressing is slow, so finished pictures are kept (by content) and used again.
  const src = readFileSync(`${site}img/screens/${code}-${n}.webp`), key = createHash('sha1').update(src).digest('hex'), to = `${out}img/screens/${code}-${n}-${w}`
  return [['avif', { quality: 38, effort: 6 }], ['webp', { quality: 72 }]].map(async ([kind, how]) => { const kept = `${cache}${key}-${w}-q${how.quality}.${kind}`
    if (!existsSync(kept)) writeFileSync(kept, await sharp(src).resize(w).toFormat(kind, how).toBuffer()); cpSync(kept, `${to}.${kind}`) })
})))

const offered = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
// The app's own plant drawings (src/lib/botany.ts), small for lists and larger for the first page.
const plant = (c) => c.replace(/[^A-Za-z]/g, '')
for (const c of offered) await sharp(at(`../public/botany/${plant(c)}${c === 'Cotton' ? '' : '-small'}.webp`)).resize(c === 'Cotton' ? 440 : 220).webp({ quality: 78 }).toFile(`${out}img/plants/${plant(c)}.webp`)
const ills = (c) => Object.entries(CONDITIONS).filter(([id, d]) => cropOf(id) === c && d.severity !== 'healthy')
const problems = offered.reduce((n, c) => n + ills(c).length, 0)
const apkDir = at('../../../'), apk = readdirSync(apkDir).filter((f) => /^CropDiseaseDetector-[\d.]+\.apk$/.test(f)).sort((a, b) => a.slice(0, -4).localeCompare(b.slice(0, -4), 'en', { numeric: true })).at(-1)
if (!apk) throw new Error('No CropDiseaseDetector-*.apk next to the project')
const apkFile = readFileSync(apkDir + apk)
const base = {
  crops: offered.length, problems, langs: LANGS.length, kcc: facts.kcc.value, kccTel: facts.kcc.value.replace(/-/g, ''), kvks: facts.kvks.value, kvkPage: facts.kvkPage.url,
  field: Math.round(metrics.field * 100), fieldPhotos: metrics.fieldPhotos, right: Math.round(metrics.field * metrics.fieldPhotos), sickPhotos: metrics.sickPhotos, sickRight: Math.round(metrics.sick * metrics.sickPhotos), modelVersion: model.version, sick: Math.round(metrics.sick * 100), old: facts.oldModel.value,
  apkVersion: apk.match(/-([\d.]+)\.apk/)[1], apkSize: Math.round(apkFile.length / 1e6), apkHash: createHash('sha256').update(apkFile).digest('hex'),
}
const files = Object.fromEntries(LANGS.map((l) => [l.code, json(`${site}lang/${l.code}.json`)]))
const words = (code) => { const f = files[code], i = LANGS.findIndex((l) => l.code === code)
  return { ...Object.fromEntries(Object.entries(f.fromApp).map(([k, a]) => { if (!S[a]) throw new Error(`The app has no string "${a}"`); return [k, S[a][i]] })), ...f.reviewed, ...f.needsReview } }
const keys = Object.keys(words('en')).sort().join()

// Keep only the letters and weights the design uses.
const SCRIPT = { en: 'latin', hi: 'devanagari', te: 'telugu', ta: 'tamil', kn: 'kannada' }
const cut = (family, text, min) => subsetFont(readFileSync(at(`../node_modules/@fontsource-variable/${family}/files/${family}-${family.replace('noto-sans-', '').replace(/^(inter|manrope)$/, 'latin')}-wght-normal.woff2`)),
  text + text.normalize('NFD'),       // browsers split some vowel signs into parts, so the parts must stay in the font (e2e/fonts.mjs checks this)
  { targetFormat: 'woff2', variationAxes: { wght: { min, max: 700 } } })
const font = async (family, text, name, min = 400) => { writeFileSync(`${out}fonts/${name}.woff2`, await cut(family, text, min)); return `fonts/${name}.woff2` }
const ascii = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).join('') + '·–’“”©₹é'
const latin = await font('inter', ascii, 'latin'), display = await font('manrope', ascii, 'display', 600), menuNames = LANGS.map((l) => l.name).join('')
const others = Object.entries(SCRIPT).filter(([c]) => c !== 'en')
const RANGE = { hi: 'U+0900-097F, U+200C-200D, U+A8E0-A8FF', te: 'U+0C00-0C7F', ta: 'U+0B80-0BFF', kn: 'U+0C80-0CFF' }
const css = read(`${site}style.css`).replace(/\/\*[\s\S]*?\*\//g, '').replace(/\n\s*/g, '\n').trim()
const face = (family, file, range) => `@font-face { font-family: ${family}; src: url({{root}}${file}) format('woff2'); font-weight: 400 700; font-display: swap;${range ? ` unicode-range: ${range};` : ''} }`
const layout = read(`${site}template.html`), bodies = Object.fromEntries(PAGES.map((p) => [p, read(`${site}pages/${p}.html`)]))
const appKeys = [...new Set((layout + Object.values(bodies).join('')).match(/\{\{app\.\w+/g).map((x) => x.slice(6)))]
const few = Object.fromEntries(await Promise.all(others.map(async ([c, script]) => [c, await font(`noto-sans-${script}`, menuNames, `${script}-few`)])))
const ICON = {
  home: '<path d="M4 11l8-7 8 7v8a1 1 0 0 1-1 1h-4v-6H9v6H5a1 1 0 0 1-1-1z"/>', how: '<rect x="6" y="2.5" width="12" height="19" rx="2.5"/><path d="M10.5 18h3"/>',
  crops: '<path d="M12 21v-9M12 14c-5 0-7-3-7-7 5 0 7 3 7 7zM12 12c0-4 2-7 7-7 0 5-3 7-7 7z"/>', accuracy: '<path d="M4 20V10M10 20V4M16 20v-7M21 20H3"/>',
  help: '<path d="M5 3h4l2 5-3 2a12 12 0 0 0 6 6l2-3 5 2v4a2 2 0 0 1-2 2A17 17 0 0 1 3 5a2 2 0 0 1 2-2z"/>',
}
const svg = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`
const written = []

for (const [i, { code, name, bcp }] of LANGS.entries()) {
  const t = words(code)
  if (Object.keys(t).sort().join() !== keys) throw new Error(`lang/${code}.json does not have the same strings as en.json`)
  for (const k of appKeys) t[`app.${k}`] = S[k][i].replaceAll('\u00ad', '')
  const label = { home: S.home[i], how: t['nav.how'], crops: t['nav.crops'], accuracy: t['nav.accuracy'], help: t['nav.help'] }
  const apkDate = statSync(apkDir + apk).mtime.toLocaleDateString(bcp, { day: 'numeric', month: 'long', year: 'numeric' })
  const crop = (c) => CROPS[c][i].replaceAll('\u00ad', ''), clean = (s) => s.replaceAll('\u00ad', '')
  const text = [...Object.values(t), ...offered.map(crop), ...offered.flatMap((c) => ills(c).map(([, d]) => clean(d.name[i]))), apkDate, S.home[i]].join('')
  const full = code === 'en' ? null : await font(`noto-sans-${SCRIPT[code]}`, text + menuNames + ascii, SCRIPT[code])
  const fontCss = [face('Text', latin), face('Display', display), ...others.map(([c]) => face('Local', c === code ? full : few[c], RANGE[c]))]

  const status = (c) => { const r = tested.crops[c]; return !r || !r.diseases.length || ills(c).length === 1 && r.photos === r.sick ? 'none' : r.source === 'plantdoc' ? 'out' : 'own' }
  for (const page of PAGES) {
    const depth = (code === 'en' ? 0 : 1) + (page === 'home' ? 0 : 1), root = '../'.repeat(depth)
    const to = (p, l = code) => `${root}${l === 'en' ? '' : `${l}/`}${p === 'home' ? '' : `${p}/`}` || './'
    const vars = { ...base, ...t, untested: new Intl.ListFormat(bcp, { type: 'unit', style: 'short' }).format(offered.filter((c) => !tested.crops[c]?.diseases.length).map(crop)), root, lang: code, langName: name, page, apkDate, get: to('get'), how: to('how'), cropsPage: to('crops'), accuracy: to('accuracy'), home: to('home') }
    const say = (k, more = {}) => esc((vars[k] ?? (() => { throw new Error(`No text for {{${k}}}`) })()).toString().replace(/\{(\w+)\}/g, (_, v) => more[v] ?? vars[v] ?? (() => { throw new Error(`No value for {${v}} in ${k}`) })()))
    const sizes = page === 'home' ? '290px' : '(max-width: 1040px) 45vw, 260px'
    const screen = (n, eager) => { const set = (x) => SIZES.map((w) => `${root}img/screens/${code}-${n}-${w}.${x} ${w}w`).join(', ')
      return `<picture><source type="image/avif" srcset="${set('avif')}" sizes="${sizes}"><img src="${root}img/screens/${code}-${n}-520.webp" srcset="${set('webp')}" sizes="${sizes}" alt="${say(`screen.${n}`)}" width="600" height="1200"${eager ? ' fetchpriority="high"' : ' loading="lazy"'}></picture>` }
    const icon = (c, lazy, w = 96) => `<img${lazy ? ' loading="lazy"' : ''} src="${root}img/plants/${plant(c)}.webp" alt="" width="${w}" height="${w}">`, inApp = (p) => `${root}app/#/${p}`
    const raw = {
      languages: LANGS.map((l) => `<li><a href="${to(page, l.code)}" lang="${l.code}" hreflang="${l.code}"${l.code === code ? ' aria-current="page"' : ''}>${l.name}</a></li>`).join(''),
      links: TABS.map((p) => `<a href="${to(p)}"${p === page ? ' aria-current="page"' : ''}>${esc(label[p])}</a>`).join(''),
      tabs: TABS.map((p) => `<a href="${to(p)}"${p === page ? ' aria-current="page"' : ''}>${svg(ICON[p])}<span>${esc(label[p])}</span></a>`).join(''),
      call: `<a class="call" href="tel:${base.kccTel}">${svg(ICON.help)}<span><b>${say('help.call')}</b><strong>${base.kcc}</strong><small>${say('help.hours')}</small></span></a>`,
      gardenList: offered.map((c) => `<li><a href="${esc(inApp(`check/${encodeURIComponent(c)}`))}">${icon(c, true, 110)}<b>${esc(CROPS[c][i])}</b></a></li>`).join(''),
      cropList: offered.map((c, n) => `<li data-find="${esc([crop(c), CROPS[c][0], ...ills(c).flatMap(([, d]) => [d.name[i], d.name[0]])].map(clean).join(' ').toLowerCase())}">${icon(c, n > 5)}<div><h2>${esc(CROPS[c][i])}</h2><b>${say('num.problems')}: ${ills(c).length}</b></div><ul>${ills(c).map(([, d]) => `<li>${esc(clean(d.name[i]))}</li>`).join('')}</ul><small class="${{ out: 'yes', own: 'own', none: 'no' }[status(c)]}">${say(`test.${status(c)}`)}${status(c) === 'out' ? `. ${say('acc.tested')}: ${say('acc.of', { a: tested.crops[c].diseases.length, b: ills(c).length })}` : ''}</small><p><a class="pill line" href="${esc(inApp(`check/${encodeURIComponent(c)}`))}" aria-label="${say('crops.check')}: ${esc(crop(c))}">${say('crops.check')}</a><a class="textlink" href="${esc(inApp(`guide/${encodeURIComponent(ills(c)[0][0])}`))}" aria-label="${say('crops.learn')}: ${esc(crop(c))}">${say('crops.learn')}</a></p></li>`).join(''),
      cropRows: offered.map((c) => { const r = tested.crops[c]; return `<tr><th scope="row">${esc(crop(c))}${r?.source !== 'plantdoc' && r ? ' *' : ''}</th><td>${r ? say('acc.of', { a: r.right, b: r.photos }) : '–'}</td><td>${say('acc.of', { a: r?.diseases.length ?? 0, b: ills(c).length })}</td></tr>` }).join(''),
      // The plain address opens the language chosen last time, on this device only.
      redirect: code === 'en' && page === 'home' ? `<script>try{var l=localStorage.getItem('lang');if(l&&/^(${LANGS.slice(1).map((x) => x.code).join('|')})$/.test(l)&&!location.hash)location.replace(l+'/')}catch(e){}</script>` : '',
      preload: page === 'home' ? `<link rel="preload" as="image" type="image/avif" fetchpriority="high" imagesrcset="${SIZES.map((w) => `${root}img/screens/${code}-3-${w}.avif ${w}w`).join(', ')}" imagesizes="${sizes}">` : '',
    }
    const fill = (s) => s.replace(/\{\{(!?)([\w.:]+)\}\}/g, (_, bang, k) => {
      if (k.startsWith('acc.of:')) { const [, a, b] = k.split(':'); return say('acc.of', { a: base[a], b: base[b] }) }
      if (!bang) return say(k)
      if (k.startsWith('screen:')) { const [, n, eager] = k.split(':'); return screen(n, eager) }
      if (!(k in raw)) throw new Error(`Nothing for {{!${k}}}`); return fill(raw[k])
    })
    raw.body = fill(bodies[page])
    const h1 = raw.body.match(/<h1>(.*?)<\/h1>/)[1]; vars.pageTitle = page === 'home' ? t['page.title'] : `${h1.replace(/&amp;/g, '&')} | ${t.brand}`
    raw.css = `${fontCss.join('\n').replaceAll('{{root}}', root)}\n${css}`
    const file = `${code === 'en' ? '' : `${code}/`}${page === 'home' ? '' : `${page}/`}index.html`
    mkdirSync(`${out}${file.replace('index.html', '')}`, { recursive: true }); writeFileSync(out + file, fill(layout)); written.push(file)
  }
}
const version = createHash('sha256'); for (const f of [...written, 'main.js', 'plant.js']) version.update(readFileSync(out + f))
writeFileSync(`${out}sw.js`, read(`${site}sw.js`).replace('__VERSION__', version.digest('hex').slice(0, 10)))

// A list a native speaker can go through line by line.
const en = words('en')
const table = (rows) => `| Where | English | Translation |\n|---|---|---|\n${rows.map((r) => `| ${r.map((x) => x.replaceAll('\u00ad', '').replaceAll('|', '/')).join(' | ')} |`).join('\n')}\n`
writeFileSync(`${site}TRANSLATION-REVIEW.md`, `# Texts that need a native speaker's review

None of these has been checked by a native speaker yet. They were written with care, but may sound unnatural or be wrong.

- **Website** texts are in \`site/lang/*.json\`. When a line is right, move it from \`needsReview\` to \`reviewed\`.
- **App** texts new in 4.0 are in \`app/src/strings-new.ts\`.
${LANGS.slice(1).map((l, i) => `\n## ${l.name}\n\n### Website\n\n${table(Object.entries(files[l.code].needsReview).map(([k, v]) => [`\`${k}\``, en[k], v]))}\n### App\n\n${table(Object.entries(NEW).map(([k, v]) => [`\`${k}\``, v[0], v[i + 1]]))}`).join('')}`)

if (!quick) {
  for (const f of ['sw.js', 'index.html', 'model/leaf.onnx']) if (!existsSync(at(`../dist/${f}`))) throw new Error(`The app build is incomplete: dist/${f} is missing. Run it again.`)
  cpSync(at('../dist'), `${out}app`, { recursive: true })
  writeFileSync(`${out}CropDiseaseDetector.apk`, apkFile); console.log(`with ${apk}`)
}
console.log('site/dist is ready;', readdirSync(`${out}fonts`).map((f) => `${f} ${Math.round(statSync(`${out}fonts/${f}`).size / 1024)}K`).join(', '))
