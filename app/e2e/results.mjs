// Every answer the model gives must be shown with its own crop, photo, name, urgency, example photo and steps.
//   node e2e/results.mjs [en|hi|te|ta|kn ...]   the 45 saved answers in e2e/data/model.json, opened one by one and compared with the app's own data files
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { registerHooks } from 'node:module'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
registerHooks({ resolve: (s, c, next) => { try { return next(s, c) } catch (e) { if (s.startsWith('.')) return next(`${s}.ts`, c); throw e } } })
const { CONDITIONS, CROPS, NO_HEALTHY } = await import('../src/diseases.ts'), { ACTIONS } = await import('../src/actions.ts'), { S, LANGS } = await import('../src/strings.ts')
const root = fileURLToPath(new URL('../', import.meta.url)), saved = JSON.parse(readFileSync(`${root}e2e/data/model.json`, 'utf8')), file = (id) => `${id.replace(/[^A-Za-z_]/g, '')}.webp`
const server = await preview({ root, preview: { port: 5260, strictPort: false }, logLevel: 'error' }), url = server.resolvedUrls.local[0], b = await chromium.launch({ channel: 'msedge' })
const langs = process.argv.slice(2).length ? process.argv.slice(2) : LANGS.map((l) => l.code), EB = saved.Tomato___Early_blight
// None of the saved photos ends in "not sure" or "wrong crop", so those two screens are opened with a saved answer whose status is changed. Screen test only: run.mjs flow does it with a real photo.
const rows = [...Object.entries(saved).filter(([, v]) => typeof v !== 'string'), ['Tomato___Early_blight~1', { ...EB, status: 'unsure' }], ['Tomato___Early_blight~2', { ...EB, status: 'wrongCrop' }]]
let bad = 0
const plain = (s) => s.replaceAll('\u00ad', '').replace(/\s+/g, ' ').trim()
async function one(lang) {
  const i = LANGS.findIndex((l) => l.code === lang), t = (k, crop) => S[k][i].replace('{crop}', crop ? CROPS[crop][i] : '')
  const ctx = await b.newContext({ viewport: { width: 375, height: 760 }, hasTouch: true, reducedMotion: 'reduce', serviceWorkers: 'block' }), p = await ctx.newPage(), wrong = [], low = []
  p.on('pageerror', (e) => wrong.push(e.message)); await p.addInitScript((l) => localStorage.setItem('lang', l), lang); await p.goto(url); await p.locator('.home').waitFor()
  await p.evaluate(async (list) => {
    const pics = await Promise.all(list.map(async (r) => { const im = await createImageBitmap(await (await fetch(`./ref/${r.file}`)).blob()), c = document.createElement('canvas'); c.width = c.height = 480; c.getContext('2d').drawImage(im, 0, 0, 480, 480); return c.toDataURL('image/jpeg', .8) }))
    window.pics = Object.fromEntries(list.map((r, k) => [r.id, pics[k]]))
    await new Promise((ok) => { const o = indexedDB.open('crop-checks'); o.onsuccess = () => { const x = o.result.transaction('checks', 'readwrite'), s = x.objectStore('checks'); list.forEach((r, k) => { const c = { ...r.c, id: r.id, at: Date.now() - k * 1000, crop: r.id.split('___')[0], photo: pics[k], done: [] }; s.keyPath ? s.put(c) : s.put(c, c.id) }); x.oncomplete = ok } })
  }, rows.map(([id, c]) => ({ id, c, file: file(id.split('~')[0]) })))
  const kinds = {}
  for (const [id, c] of rows) {
    const crop = id.split('___')[0], top = c.ranked[0].id, named = c.status === 'sure' || c.status === 'likely', d = CONDITIONS[top], ok = named && d.severity === 'healthy', kind = ok ? 'healthy' : c.status; kinds[kind] = (kinds[kind] ?? 0) + 1
    await p.evaluate((h) => { location.hash = `/result/${encodeURIComponent(h)}` }, id); await p.waitForFunction((k) => document.querySelector('.look img')?.src === window.pics[k], id, { timeout: 8000 }).catch(() => wrong.push(`${id}: another photo`))
    const s = await p.evaluate(() => { const q = (x) => document.querySelector(x)?.innerText ?? '', edge = document.querySelector('.tabs').getBoundingClientRect().top, at = (x) => document.querySelector(x)?.getBoundingClientRect(); return {
      bar: q('.bar h1'), h1: q('.verdict h1'), over: q('.verdict .over'), urgent: q('.verdict .urgent'), match: q('.match'), refs: [...document.querySelectorAll('.look img')].map((x) => x.getAttribute('src')).slice(1), steps: [...document.querySelectorAll('.say > .steps label span')].map((x) => x.innerText), say: q('.say'), call: !!document.querySelector('.call'), again: document.querySelector('.say a[href^="#/scan/"], .say a[href="#/check"]')?.getAttribute('href'),
      others: [...document.querySelectorAll('.others b')].map((x) => x.innerText), fit: document.documentElement.scrollWidth <= innerWidth, first: ['.verdict h1', '.urgent', '.tools button'].every((x) => !at(x) || at(x).bottom <= edge), step: at('.say > .steps label')?.top < edge, percent: /\d\s*%/.test(q('.result')) } })
    const is = (what, cond) => cond || wrong.push(`${id}: ${what}`), steps = named ? (ok && d.later.length ? d.later : d.now).map((a) => plain(ACTIONS[a][i])) : []
    is('crop', plain(s.bar).startsWith(plain(CROPS[crop][i]))); is('fits', s.fit); is('answer on the first screen', s.first); is('no percentage', !s.percent)
    if (named) { is('name', plain(s.h1) === plain(ok ? t('healthy') : d.name[i])); is('example photo', s.refs.length === 1 && s.refs[0].endsWith(file(top))); is('match words', plain(s.match).startsWith(plain(t(c.status)))); is('sign', plain(s.say).includes(plain(d.sign[i]))); is('steps', JSON.stringify(s.steps.map(plain)) === JSON.stringify(steps)); if (NO_HEALTHY.has(crop)) is('healthy note', plain(s.say).includes(plain(t('noHealthyNote', crop)))); if (!s.step) low.push(id) }
    else { is('unsure title', plain(s.h1) === plain(c.status === 'unsure' ? t('unsureTitle') : t('wrongTitle', crop))); is('no steps', !s.steps.length); is('no example claimed', !s.refs.length) }
    if (c.status === 'unsure') is('candidates in order', JSON.stringify(s.others.map(plain)) === JSON.stringify(c.ranked.slice(0, 3).map((r) => plain(CONDITIONS[r.id].name[i]))))
    if (named && !ok) { is('possible', plain(s.over) === plain(t('possible'))); is('urgency', plain(s.urgent) === plain(t(d.severity))) }
    is('expert', s.call === !ok); is('follow-up', c.status === 'wrongCrop' ? s.again === '#/check' : s.again === `#/scan/${id}`)
  }
  if (wrong.length) bad++
  console.log(wrong.length ? 'FAIL' : 'PASS', lang, `${rows.length} answers shown with their own crop, photo, name, urgency, example and steps`, JSON.stringify(kinds), `first step below the first screen: ${low.length}`, wrong.slice(0, 6).join(' | ')); await ctx.close()
}
await Promise.all([0, 1].map(async (k) => { for (const l of langs.filter((_, j) => j % 2 === k)) await one(l).catch((e) => { bad++; console.log('FAIL', l, e.message.slice(0, 300)) }) }))
await b.close(); server.httpServer.close(); process.exit(bad ? 1 : 0)
