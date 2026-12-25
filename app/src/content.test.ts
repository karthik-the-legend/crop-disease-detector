import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { ACTIONS } from './actions'
import { decide, judge, merge, quality, softmax } from './decide'
import { hours, spans, type Hourly } from './lib/weather'
import { CONDITIONS, CROPS, NO_HEALTHY, ONLY_HEALTHY, cropOf } from './diseases'
import { S } from './strings'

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
