import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { ACTIONS } from './actions'
import { decide, judge, merge, quality, rank, softmax } from './decide'
import { hours, spans, type Hourly } from './lib/weather'
import { CONDITIONS, CROPS, NO_HEALTHY, ONLY_HEALTHY, cropOf } from './diseases'
import { S } from './strings'
import { NEW } from './strings-new'
import { sound, toTensor } from './lib/engine'
import { replaced } from './lib/replaced'
import { CROPS_3D, file } from './lib/botany'
import { chain } from './lib/chain'
import type { Check } from './lib/store'

const script = [/[A-Za-z]/, /[\u0900-\u097F]/, /[\u0C00-\u0C7F]/, /[\u0B80-\u0BFF]/, /[\u0C80-\u0CFF]/]
const T = { crop: 0.15, sure: 0.8, likely: 0.5 }

describe('guide content', () => {
  const all = [...Object.values(ACTIONS), ...Object.values(S), ...Object.values(CROPS),
    ...Object.values(CONDITIONS).flatMap((c) => [c.name, c.sign])]
  it('has every text in all five scripts', () => {
    for (const row of all) row.forEach((v, i) => expect(v, `${row[0]} [${i}]`).toMatch(script[i]))
  })
  it('never mixes two Indian scripts in one text', () => {
    for (const row of all) row.forEach((v, i) =>
      script.slice(1).forEach((re, k) => { if (k + 1 !== i) expect(v, v).not.toMatch(re) }))
  })
  it('keeps the crop placeholder in every language', () => {
    for (const row of Object.values(S)) expect(new Set(row.map((v) => v.includes('{crop}'))).size, row[0]).toBe(1)
  })
  it('gives no doses and names no antibiotic', () => {
    for (const a of Object.values(ACTIONS)) expect(a[0]).not.toMatch(/\d+\s*(g|ml|kg|%|ppm)\b|strepto|tetracycl/i)
  })
  it('never offers a fungicide for a virus or pest', () => {
    for (const [id, c] of Object.entries(CONDITIONS))
      if (['virus', 'pest', 'disorder'].includes(c.kind)) expect(c.now.join(), id).not.toMatch(/fungicide|copper/)
  })
  it('covers every class the shipped model can predict', () => {
    const meta = JSON.parse(readFileSync('public/model/meta.json', 'utf8'))
    expect([...meta.classes].sort()).toEqual(Object.keys(CONDITIONS).sort())
  })
  it('matches the backend severity table', () => {
    const py = readFileSync('../backend/config.py', 'utf8')
    for (const [, id, sev] of py.matchAll(/"([^"]+___[^"]+)"\s*: SEVERITY_(\w+)/g))
      if (!id.endsWith('healthy')) expect(CONDITIONS[id].severity, id).toBe(sev.toLowerCase())
  })
})

describe('decide', () => {
  const ids = ['Tomato___Late_blight', 'Tomato___Early_blight', 'Tomato___healthy', 'Rice___Blast', 'Rice___Tungro', 'Orange___Haunglongbing_(Citrus_greening)']
  it('ranks only the chosen crop', () => {
    const v = decide(ids, [0.3, 0.02, 0.02, 0.6, 0.04, 0.02], 'Tomato', T)
    expect(v.status).toBe('sure')
    expect(v.ranked.every((r) => cropOf(r.id) === 'Tomato')).toBe(true)
  })
  it('flags a photo of something else', () =>
    expect(decide(ids, [0.02, 0.02, 0.01, 0.9, 0.05, 0], 'Tomato', T).status).toBe('wrongCrop'))
  it('refuses to choose between two close diseases', () =>
    expect(decide(ids, [0.45, 0.44, 0.1, 0, 0, 0.01], 'Tomato', T).status).toBe('unsure'))
  it('never claims certainty for a crop with no healthy photos', () => {
    expect(NO_HEALTHY).toEqual(new Set(['Rice', 'Orange', 'Squash']))
    expect(decide(ids, [0, 0, 0, 0.99, 0.01, 0], 'Rice', T).status).toBe('likely')
  })
  it('does not treat a lone class as certain', () =>
    expect(decide(ids, [0.3, 0.2, 0.1, 0.1, 0.1, 0.2], 'Orange', T).status).toBe('unsure'))
  it('knows which crops it cannot diagnose', () =>
    expect(ONLY_HEALTHY).toEqual(new Set(['Soybean', 'Blueberry', 'Raspberry'])))
})

describe('numbers', () => {
  it('softmax sums to one and is stable for large scores', () => {
    const p = softmax([1000, 999, 0])
    expect(p.reduce((a, b) => a + b)).toBeCloseTo(1)
    expect(p[0]).toBeCloseTo(0.731, 2)
  })
  const img = (f: (x: number, y: number) => number[]) => {
    const a = new Uint8ClampedArray(64 * 64 * 4)
    for (let i = 0; i < 4096; i++) a.set([...f(i % 64, i >> 6), 255], i * 4)
    return a
  }
  it('spots unusable photos', () => {
    expect(quality(img(() => [5, 8, 5]), 64)).toBe('dark')
    expect(quality(img(() => [250, 250, 250]), 64)).toBe('bright')
    expect(quality(img((x) => (x % 2 ? [90, 90, 200] : [60, 60, 180])), 64)).toBe('noPlant')
    expect(quality(img(() => [60, 140, 50]), 64)).toBe('blurry')
    expect(quality(img((x, y) => ((x + y) % 2 ? [60, 150, 50] : [40, 90, 30])), 64)).toBeNull()
  })
})

describe('several leaves of one plant', () => {
  const A = 'Tomato___Early_blight', B = 'Tomato___Late_blight'
  const leaf = (a: number, mass = 0.9) => ({ mass, ranked: [{ id: A, p: a }, { id: B, p: 1 - a }] })
  it('lets two clear leaves outvote one odd leaf', () => {
    const m = merge([leaf(0.3), leaf(0.9), leaf(0.9)])
    expect(m.ranked[0].id).toBe(A)
    expect(m.ranked[0].p).toBeCloseTo(0.7)
    expect(judge(m, 'Tomato', T).status).toBe('likely')
  })
  it('changes nothing for a single leaf', () => expect(merge([leaf(0.8)])).toEqual(leaf(0.8)))
  it('never claims a strong match from poor photos', () => {
    expect(judge(leaf(0.95), 'Tomato', T).status).toBe('sure')
    expect(judge(leaf(0.95), 'Tomato', T, true).status).toBe('likely')
  })
})

describe('spray weather', () => {
  const make = (o: Partial<Record<'rain' | 'prob' | 'wind', Record<number, number>>> = {}): Hourly => ({
    time: Array.from({ length: 72 }, (_, i) => `2026-07-0${1 + Math.floor(i / 24)}T${String(i % 24).padStart(2, '0')}:00`),
    precipitation: Array.from({ length: 72 }, (_, i) => o.rain?.[i] ?? 0),
    precipitation_probability: Array.from({ length: 72 }, (_, i) => o.prob?.[i] ?? 0),
    wind_speed_10m: Array.from({ length: 72 }, (_, i) => o.wind?.[i] ?? 3),
  })
  const at = (h: Hourly, day: number, hour: number, now = '2026-07-01T06:15') => hours(h, now).find((x) => x.day === day && x.hour === hour)?.why
  it('offers calm dry mornings and evenings, not midday', () => {
    expect(spans(hours(make(), '2026-07-01T06:15')).filter((s) => !s.day)).toEqual([
      { day: 0, from: 6, to: 11, why: 'good' }, { day: 0, from: 11, to: 15, why: 'hot' }, { day: 0, from: 15, to: 18, why: 'good' }])
  })
  it('needs four dry hours after spraying, across midnight too', () => {
    expect(at(make({ rain: { 12: 1 } }), 0, 8)).toBe('rain')
    expect(at(make({ rain: { 12: 1 } }), 0, 7)).toBe('good')
    expect(at(make({ prob: { 20: 60 } }), 0, 16)).toBe('rain')
  })
  it('stops for wind, and skips hours that have passed', () => {
    expect(at(make({ wind: { 9: 14 } }), 0, 9)).toBe('wind')
    expect(at(make(), 0, 9, '2026-07-01T10:40')).toBeUndefined()
    expect(at(make(), 0, 10, '2026-07-01T10:40')).toBe('good')
  })
})

const LOCK = {
  'src/decide.ts': 'f781ed9a7724b84f',
  'src/diseases.ts': 'f939a4d8f9dbed6b',
  'src/actions.ts': 'ba4fc611b80ee123',
  'src/lib/worker.ts': '0707beebeb1fbc96',
  'public/model/meta.json': '959a2b3a5ed4204b',
  'public/model/leaf.onnx': '018ffde27c792239',
}
/** A redesign must not touch what the app tells a farmer. If one of these files is changed on purpose, change its hash here in the same commit. */
describe('model and advice are locked', () => {
  const sha = (f: string) => createHash('sha256').update(f.endsWith('.onnx') ? readFileSync(f) : readFileSync(f, 'utf8').replaceAll('\r\n', '\n')).digest('hex').slice(0, 16)
  it.each(Object.entries(LOCK))('%s is unchanged', (f, want) => expect(sha(f)).toBe(want))
  it('prepares a photo as in training: 3 x 224 x 224, RGB planes, ImageNet mean and spread', () => {
    const n = 224 * 224, px = new Uint8ClampedArray(n * 4)
    for (let i = 0; i < n; i++) px.set([255, 0, 128, 255], i * 4)
    const t = toTensor(px, 224)
    expect(t.length).toBe(3 * n)
    expect([t[0], t[n], t[2 * n], t[3 * n - 1]].map((v) => +v.toFixed(4))).toEqual([2.2489, -2.0357, 0.4265, 0.4265])
  })
  it('keeps the shipped thresholds, temperature and class order', () => {
    const m = JSON.parse(readFileSync('public/model/meta.json', 'utf8'))
    expect(m.version).toBe('2.0'); expect(m.size).toBe(224); expect(m.classes.length).toBe(48)
    expect(m.temperature).toBeCloseTo(0.9); expect(m.thresholds.sure).toBeCloseTo(0.7); expect(m.thresholds.likely).toBeCloseTo(0.5)
  })
})

describe('new in 4.0', () => {
  it('adds words without replacing an old one', () => {
    const old = readFileSync('src/strings.ts', 'utf8')
    for (const k of Object.keys(NEW)) expect(old, k).not.toMatch(new RegExp(`^  ${k}: `, 'm'))
  })
  it('has a drawing of the plant and the leaf for every crop it can check', () => {
    const can = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
    expect([...CROPS_3D].sort()).toEqual([...can].sort())
    for (const c of can) for (const e of ['', '-leaf', '-small']) expect(existsSync(`public/botany/${file(c)}${e}.webp`), c + e).toBe(true)
  })
  it('joins the checks of one plant and leaves others out', () => {
    const c = (id: string, at: number, prev?: string) => ({ id, at, prev }) as Check, list = [c('c', 3, 'b'), c('x', 3), c('b', 2, 'a'), c('a', 1)]
    for (const id of ['a', 'b', 'c']) expect(chain(list, id).map((x) => x.id)).toEqual(['c', 'b', 'a'])
    expect(chain(list, 'x').map((x) => x.id)).toEqual(['x'])
  })
})

describe('audit', () => {
  const meta = JSON.parse(readFileSync('public/model/meta.json', 'utf8')), told = JSON.parse(readFileSync('../training/results.json', 'utf8')).offered_crops
  it('broken model numbers are an error, never an answer', () => {
    expect(() => sound([NaN, 1, 2], 3)).toThrow(); expect(() => sound([Infinity, 1, 2], 3)).toThrow(); expect(() => sound([1, 2], 3)).toThrow(); expect(() => sound(new Float32Array([1, 2, 3]), 3)).not.toThrow()
  })
  it('every crop on offer is judged by exactly its own model classes', () => {
    for (const crop of Object.keys(CROPS)) {
      const own = meta.classes.filter((c: string) => c.startsWith(`${crop}___`)), r = rank(meta.classes, meta.classes.map(() => 1 / meta.classes.length), crop).ranked.map((x) => x.id)
      expect(own.length, crop).toBeGreaterThan(0); expect([...r].sort(), crop).toEqual([...own].sort())
    }
  })
  it('the accuracy shown is the accuracy measured', () => {
    expect([meta.metrics.fieldPhotos, meta.metrics.sickPhotos]).toEqual([told.photos, told.sick])
    expect(meta.metrics.field).toBeCloseTo(told.right / told.photos, 6); expect(meta.metrics.sick).toBeCloseTo(told.sick_right / told.sick, 6)
    const once = told.strong / (told.strong - told.strong_right); expect(once).toBeGreaterThan(7); expect(once).toBeLessThan(8)      // the website: "wrong about 1 time in 7 or 8"
  })
  it('a later clear answer replaces an old one, an unsure photo does not', () => {
    const c = (id: string, prev?: string, status = 'sure') => ({ id, prev, status }) as Check
    expect([...replaced([c('b', 'a'), c('a'), c('d', 'c', 'unsure'), c('c')])]).toEqual(['a'])
  })
})
