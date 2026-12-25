// Turns raw model scores into something it is honest to tell a farmer.
import { CONDITIONS, NO_HEALTHY, cropOf } from './diseases'

export interface Ranked { id: string; p: number }
export type Verdict =
  | { status: 'sure' | 'likely'; top: Ranked; ranked: Ranked[] }
  | { status: 'unsure'; ranked: Ranked[] }
  | { status: 'wrongCrop'; ranked: Ranked[] }

export interface Thresholds { crop: number; sure: number; likely: number }

export function softmax(logits: ArrayLike<number>, temperature = 1): number[] {
  const z = Array.from(logits, (v) => v / temperature)
  const m = Math.max(...z)
  const e = z.map((v) => Math.exp(v - m))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}

/**
 * The farmer has told us the crop, so rank only that crop's conditions. How
 * much total probability the model put on the crop is kept as a separate
 * check: when it is tiny, the photo is probably not that crop (or not a leaf).
 */
export function rank(classes: string[], probs: number[], crop: string): { ranked: Ranked[]; mass: number } {
  const own = classes.map((id, i) => ({ id, p: probs[i] })).filter((r) => cropOf(r.id) === crop && r.id in CONDITIONS)
  const mass = own.reduce((a, r) => a + r.p, 0)
  return { mass, ranked: own.map((r) => ({ id: r.id, p: mass > 0 ? r.p / mass : 0 })).sort((a, b) => b.p - a.p) }
}

/** `soft`: the farmer asked for an answer on a poor photo, so never claim to be sure. */
export function judge({ ranked, mass }: { ranked: Ranked[]; mass: number }, crop: string, t: Thresholds, soft = false): Verdict {
  if (mass < t.crop) return { status: 'wrongCrop', ranked }
  const top = ranked[0]
  // One known condition: its share is always 100%, which says nothing. Judge by
  // the overall score and never claim more than "likely".
  if (ranked.length === 1) return mass >= t.sure ? { status: 'likely', top, ranked } : { status: 'unsure', ranked }
  if (top.p < t.likely) return { status: 'unsure', ranked }
  // No healthy photos in training for this crop: a healthy leaf would still be
  // given a disease name, so never claim to be sure.
  const sure = top.p >= t.sure && !NO_HEALTHY.has(crop) && !soft
  return { status: sure ? 'sure' : 'likely', top, ranked }
}

export const decide = (classes: string[], probs: number[], crop: string, t: Thresholds) => judge(rank(classes, probs, crop), crop, t)

/** Several leaves of one plant: average what the model said about each. */
export function merge(leaves: { ranked: Ranked[]; mass: number }[]): { ranked: Ranked[]; mass: number } {
  const n = leaves.length, sum = new Map<string, number>()
  for (const l of leaves) for (const r of l.ranked) sum.set(r.id, (sum.get(r.id) ?? 0) + r.p / n)
  return { mass: leaves.reduce((a, l) => a + l.mass / n, 0), ranked: [...sum].map(([id, p]) => ({ id, p })).sort((a, b) => b.p - a.p) }
}

export type QualityIssue = 'dark' | 'bright' | 'blurry' | 'noPlant'

/** Checks from backend/image_quality.py on a square RGBA image. The blur limit is lower: 25 refused 7% of real rice photos. */
export function quality(px: Uint8ClampedArray, side: number): QualityIssue | null {
  const n = side * side
  const g = new Float32Array(n)
  let sum = 0, plant = 0
  for (let i = 0; i < n; i++) {
    const r = px[i * 4], gr = px[i * 4 + 1], b = px[i * 4 + 2]
    g[i] = 0.299 * r + 0.587 * gr + 0.114 * b
    sum += g[i]
    const max = Math.max(r, gr, b), min = Math.min(r, gr, b), d = max - min
    if (max > 30 && d / max > 0.13) {
      const h = max === r ? (((gr - b) / d) * 60 + 360) % 360 : max === gr ? ((b - r) / d) * 60 + 120 : ((r - gr) / d) * 60 + 240
      if (h >= 25 && h <= 170) plant++          // yellow and tan too: sick leaves are often not green
    }
  }
  const mean = sum / n
  if (mean < 25) return 'dark'
  if (mean > 235) return 'bright'
  if (plant / n < 0.1) return 'noPlant'
  let s = 0, s2 = 0, k = 0
  for (let y = 1; y < side - 1; y++) for (let x = 1; x < side - 1; x++) {
    const i = y * side + x
    const l = g[i - 1] + g[i + 1] + g[i - side] + g[i + side] - 4 * g[i]
    s += l; s2 += l * l; k++
  }
  return s2 / k - (s / k) ** 2 < 10 ? 'blurry' : null
}
