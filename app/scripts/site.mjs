// Builds the website: site/ (sources) -> site/dist/ (upload this folder to any static host).
// Six pages in each of five languages, with one small font per script. Add --quick to skip the app and APK.
import { createHash } from 'node:crypto'
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import sharp from 'sharp'
import subsetFont from 'subset-font'
import { CONDITIONS, CROPS, ONLY_HEALTHY, cropOf } from '../src/diseases.ts'
import { LANGS, S } from '../src/strings.ts'

const at = (p) => fileURLToPath(new URL(p, import.meta.url)), site = at('../../site/'), out = `${site}dist/`
const read = (p) => readFileSync(p, 'utf8'), json = (p) => JSON.parse(read(p)), quick = process.argv.includes('--quick')
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;')
const facts = json(`${site}facts.json`), metrics = json(at('../public/model/meta.json')).metrics

const PAGES = ['home', 'how', 'crops', 'accuracy', 'help', 'get'], TABS = PAGES.slice(0, 5)
const tested = json(at('../../training/results.json')).offered_crops
if (tested.right / tested.photos !== metrics.field && Math.abs(tested.right / tested.photos - metrics.field) > .001) throw new Error('training/results.json and the shipped model disagree about the accuracy. Run training/per_crop.py.')

rmSync(out, { recursive: true, force: true }); mkdirSync(`${out}fonts`, { recursive: true })
cpSync(`${site}img`, `${out}img`, { recursive: true, filter: (f) => !/[\\/]screens[\\/]/.test(f) }); cpSync(`${site}main.js`, `${out}main.js`)

// Real app screens (e2e/site-shots.mjs), in two sizes and two formats.
const SIZES = [300, 520], SCREENS = [1, 2, 3, 4]; mkdirSync(`${out}img/screens`, { recursive: true })
for (const { code } of LANGS) await Promise.all(SCREENS.flatMap((n) => SIZES.flatMap((w) => {
  const im = sharp(`${site}img/screens/${code}-${n}.webp`).resize(w), to = `${out}img/screens/${code}-${n}-${w}`
  return [im.clone().avif({ quality: 48, effort: 4 }).toFile(`${to}.avif`), im.clone().webp({ quality: 72 }).toFile(`${to}.webp`)]
})))

const offered = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
const ills = (c) => Object.entries(CONDITIONS).filter(([id, d]) => cropOf(id) === c && d.severity !== 'healthy')
const problems = offered.reduce((n, c) => n + ills(c).length, 0)
const apkDir = at('../../../'), apk = readdirSync(apkDir).filter((f) => /^CropDiseaseDetector-[\d.]+\.apk$/.test(f)).sort((a, b) => a.localeCompare(b, 'en', { numeric: true })).at(-1)
if (!apk) throw new Error('No CropDiseaseDetector-*.apk next to the project')
const apkFile = readFileSync(apkDir + apk)
const base = {
  crops: offered.length, problems, langs: LANGS.length, kcc: facts.kcc.value, kccTel: facts.kcc.value.replace(/-/g, ''), kvks: facts.kvks.value, kvkPage: facts.kvkPage.url,
  field: Math.round(metrics.field * 100), fieldPhotos: metrics.fieldPhotos, sick: Math.round(metrics.sick * 100), old: facts.oldModel.value,
  apkVersion: apk.match(/-([\d.]+)\.apk/)[1], apkSize: Math.round(apkFile.length / 1e6), apkHash: createHash('sha256').update(apkFile).digest('hex'),
}
const files = Object.fromEntries(LANGS.map((l) => [l.code, json(`${site}lang/${l.code}.json`)]))
const words = (code) => { const f = files[code], i = LANGS.findIndex((l) => l.code === code)
  return { ...Object.fromEntries(Object.entries(f.fromApp).map(([k, a]) => { if (!S[a]) throw new Error(`The app has no string "${a}"`); return [k, S[a][i]] })), ...f.reviewed, ...f.needsReview } }
const keys = Object.keys(words('en')).sort().join()

// "wdth" files hold both the weight and width axes; keep only the weights the design uses.
const SCRIPT = { en: 'latin', hi: 'devanagari', te: 'telugu', ta: 'tamil', kn: 'kannada' }
const cut = (script, text) => subsetFont(readFileSync(at(`../node_modules/@fontsource-variable/anek-${script}/files/anek-${script}-${script}-wdth-normal.woff2`)),
  text + text.normalize('NFD'),       // browsers split some vowel signs into parts, so the parts must stay in the font (e2e/fonts.mjs checks this)
  { targetFormat: 'woff2', variationAxes: { wght: { min: 400, max: 700 }, wdth: 100 } })
const font = async (script, text, name) => { writeFileSync(`${out}fonts/${name}.woff2`, await cut(script, text)); return `fonts/${name}.woff2` }
const ascii = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).join('') + '·–’“”©₹é'
const latin = await font('latin', ascii, 'latin'), menuNames = LANGS.map((l) => l.name).join('')
const others = Object.entries(SCRIPT).filter(([c]) => c !== 'en')
const RANGE = { hi: 'U+0900-097F, U+200C-200D, U+A8E0-A8FF', te: 'U+0C00-0C7F', ta: 'U+0B80-0BFF', kn: 'U+0C80-0CFF' }
const css = read(`${site}style.css`).replace(/\/\*[\s\S]*?\*\//g, '').replace(/\n\s*/g, '\n').trim()
const face = (family, file, range) => `@font-face { font-family: ${family}; src: url({{root}}${file}) format('woff2'); font-weight: 400 700; font-display: swap;${range ? ` unicode-range: ${range};` : ''} }`
const layout = read(`${site}template.html`), bodies = Object.fromEntries(PAGES.map((p) => [p, read(`${site}pages/${p}.html`)]))
const appKeys = [...new Set((layout + Object.values(bodies).join('')).match(/\{\{app\.\w+/g).map((x) => x.slice(6)))]
const few = Object.fromEntries(await Promise.all(others.map(async ([c, script]) => [c, await font(script, menuNames, `${script}-few`)])))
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
  const full = code === 'en' ? null : await font(SCRIPT[code], text + menuNames + ascii, SCRIPT[code])
  const fontCss = [face('Anek', latin), ...others.map(([c]) => face('Anek', c === code ? full : few[c], RANGE[c]))]

  for (const page of PAGES) {
    const depth = (code === 'en' ? 0 : 1) + (page === 'home' ? 0 : 1), root = '../'.repeat(depth)
    const to = (p, l = code) => `${root}${l === 'en' ? '' : `${l}/`}${p === 'home' ? '' : `${p}/`}` || './'
    const vars = { ...base, ...t, root, lang: code, langName: name, page, apkDate, get: to('get'), how: to('how'), cropsPage: to('crops'), accuracy: to('accuracy'), home: to('home') }
    const say = (k, more = {}) => esc((vars[k] ?? (() => { throw new Error(`No text for {{${k}}}`) })()).toString().replace(/\{(\w+)\}/g, (_, v) => more[v] ?? vars[v] ?? (() => { throw new Error(`No value for {${v}} in ${k}`) })()))
    const sizes = page === 'home' ? '290px' : '(max-width: 1040px) 45vw, 260px'
    const screen = (n, eager) => { const set = (x) => SIZES.map((w) => `${root}img/screens/${code}-${n}-${w}.${x} ${w}w`).join(', ')
      return `<picture><source type="image/avif" srcset="${set('avif')}" sizes="${sizes}"><img src="${root}img/screens/${code}-${n}-520.webp" srcset="${set('webp')}" sizes="${sizes}" alt="${say(`screen.${n}`)}" width="600" height="1200"${eager ? '' : ' loading="lazy"'}></picture>` }
    const status = (c) => { const r = tested.crops[c]; return !r || !r.diseases.length || ills(c).length === 1 && r.photos === r.sick ? 'none' : r.source === 'plantdoc' ? 'out' : 'own' }
    const icon = (c, lazy) => `<img${lazy ? ' loading="lazy"' : ''} src="${root}img/crops/${c.replace(/[^A-Za-z]/g, '')}.svg" alt="" width="48" height="48">`
    const list = new Intl.ListFormat(bcp, { type: 'unit', style: 'short' })
    const raw = {
      languages: LANGS.map((l) => `<li><a href="${to(page, l.code)}" lang="${l.code}" hreflang="${l.code}"${l.code === code ? ' aria-current="page"' : ''}>${l.name}</a></li>`).join(''),
      links: TABS.map((p) => `<a href="${to(p)}"${p === page ? ' aria-current="page"' : ''}>${esc(label[p])}</a>`).join(''),
      tabs: TABS.map((p) => `<a href="${to(p)}"${p === page ? ' aria-current="page"' : ''}>${svg(ICON[p])}<span>${esc(label[p])}</span></a>`).join(''),
      call: `<a class="call" href="tel:${base.kccTel}">${svg(ICON.help)}<span><b>${say('help.call')}</b><strong>${base.kcc}</strong><small>${say('help.hours')}</small></span></a>`,
      cropList: offered.map((c, n) => `<li>${icon(c, n > 5)}<h2>${esc(crop(c))}</h2><p>${esc(list.format(ills(c).map(([, d]) => clean(d.name[i]))))}</p><small class="${{ out: 'yes', own: 'own', none: 'no' }[status(c)]}">${say(`test.${status(c)}`)}${status(c) === 'out' ? `. ${say('acc.tested')}: ${say('acc.of', { a: tested.crops[c].diseases.length, b: ills(c).length })}` : ''}</small></li>`).join(''),
      cropRows: offered.map((c) => { const r = tested.crops[c]; return `<tr><th scope="row">${esc(crop(c))}${r?.source !== 'plantdoc' && r ? ' *' : ''}</th><td>${r ? say('acc.of', { a: r.right, b: r.photos }) : '–'}</td><td>${say('acc.of', { a: r?.diseases.length ?? 0, b: ills(c).length })}</td></tr>` }).join(''),
      // The plain address opens the language chosen last time, on this device only.
      redirect: code === 'en' && page === 'home' ? `<script>try{var l=localStorage.getItem('lang');if(l&&/^(${LANGS.slice(1).map((x) => x.code).join('|')})$/.test(l)&&!location.hash)location.replace(l+'/')}catch(e){}</script>` : '',
      preload: page === 'home' ? `<link rel="preload" as="image" type="image/avif" imagesrcset="${SIZES.map((w) => `${root}img/screens/${code}-3-${w}.avif ${w}w`).join(', ')}" imagesizes="${sizes}">` : '',
    }
    const fill = (s) => s.replace(/\{\{(!?)([\w.:]+)\}\}/g, (_, bang, k) => {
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
const version = createHash('sha256'); for (const f of [...written, 'main.js']) version.update(readFileSync(out + f))
writeFileSync(`${out}sw.js`, read(`${site}sw.js`).replace('__VERSION__', version.digest('hex').slice(0, 10)))

// A list a native speaker can go through line by line.
const en = words('en')
writeFileSync(`${site}TRANSLATION-REVIEW.md`, `# Website strings that need a native speaker's review\n\nBuilt from \`site/lang/*.json\`. When a line is right, move it from \`needsReview\` to \`reviewed\`.\n${LANGS.slice(1).map((l) => `\n## ${l.name}\n\n| Where | English | ${l.name} |\n|---|---|---|\n${Object.entries(files[l.code].needsReview).map(([k, v]) => `| \`${k}\` | ${en[k]} | ${v} |`).join('\n')}\n`).join('')}`)

if (!quick) {
  for (const f of ['sw.js', 'index.html', 'model/leaf.onnx']) if (!existsSync(at(`../dist/${f}`))) throw new Error(`The app build is incomplete: dist/${f} is missing. Run it again.`)
  cpSync(at('../dist'), `${out}app`, { recursive: true })
  writeFileSync(`${out}CropDiseaseDetector.apk`, apkFile); console.log(`with ${apk}`)
}
console.log('site/dist is ready;', readdirSync(`${out}fonts`).map((f) => `${f} ${Math.round(statSync(`${out}fonts/${f}`).size / 1024)}K`).join(', '))
