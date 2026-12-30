import { judge, quality, rank, softmax, type QualityIssue, type Thresholds, type Verdict } from '../decide'

export interface Meta {
  version: string; size: number; temperature: number; classes: string[]; thresholds: Thresholds
  metrics: { field: number; fieldPhotos: number; sick: number; sickPhotos: number; lab: number; labPhotos: number }
}
export type Outcome =
  | { kind: 'issue'; issue: QualityIssue }
  | { kind: 'ok'; verdict: Verdict; mass: number; soft: boolean; cam: number[] }

const url = (p: string) => new URL(p, document.baseURI).href
let metaP: Promise<Meta> | null = null
export const meta = () =>
  (metaP ??= fetch(url('model/meta.json')).then((r) => r.json()).catch((e) => { metaP = null; throw e }))

type Reply = { id: number; logits: Float32Array; cams: Float32Array; error?: string }
let worker: Worker | null = null
let seq = 0
const waiting = new Map<number, { ok: (r: Reply) => void; no: (e: Error) => void }>()

function call(size: number, input?: Float32Array): Promise<Reply> {
  if (!worker) {
    worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (e: MessageEvent<Reply>) => {
      const w = waiting.get(e.data.id)
      waiting.delete(e.data.id)
      if (e.data.error) w?.no(new Error(e.data.error)); else w?.ok(e.data)
    }
    worker.onerror = () => { for (const w of waiting.values()) w.no(new Error('worker')); waiting.clear(); worker = null }
  }
  const id = ++seq
  return new Promise<Reply>((ok, no) => {
    // Never leave a farmer looking at a spinner: give up, and start fresh on the next try.
    const t = setTimeout(() => { waiting.delete(id); worker?.terminate(); worker = null; no(new Error('timeout')) }, 60_000)
    waiting.set(id, { ok: (r) => { clearTimeout(t); ok(r) }, no: (e) => { clearTimeout(t); no(e) } })
    worker!.postMessage({ id, url: url('model/leaf.onnx'), input, size }, input ? [input.buffer] : [])
  })
}

/** True while the model is loading or looking at a leaf: drawings wait. */
export const busy = () => waiting.size > 0

/** Load model and runtime early, so the first check is quick. */
export let ready = false
export const warm = () => meta().then((m) => call(m.size)).then(() => { ready = true }).catch(() => undefined)

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225]
export function toTensor(px: Uint8ClampedArray, size: number): Float32Array {
  const n = size * size, t = new Float32Array(3 * n)
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) t[k * n + i] = (px[i * 4 + k] / 255 - MEAN[k]) / STD[k]
  return t
}

function draw(src: CanvasImageSource, side: number) {
  const c = document.createElement('canvas')
  c.width = c.height = side
  const x = c.getContext('2d', { willReadFrequently: true })!
  x.imageSmoothingQuality = 'high'
  x.drawImage(src, 0, 0, side, side)
  return x.getImageData(0, 0, side, side).data
}

/** Broken numbers must end as an error, never as an answer: they would otherwise slip past every threshold. */
export function sound(logits: ArrayLike<number>, classes: number) {
  if (logits.length !== classes || !Array.from(logits).every(Number.isFinite)) throw new Error('the model gave no usable answer')
}

/** The photo test alone, for words on screen before the check. The same test `check` starts with. */
export const inspect = (square: HTMLCanvasElement) => quality(draw(square, 256), 256)

/** Check one square canvas. `anyway` answers even when the photo is poor. */
export async function check(square: HTMLCanvasElement, crop: string, anyway = false): Promise<Outcome> {
  const issue = quality(draw(square, 256), 256)
  if (issue && !anyway) return { kind: 'issue', issue }
  const m = await meta()
  const r = await call(m.size, toTensor(draw(square, m.size), m.size))
  sound(r.logits, m.classes.length)
  const own = rank(m.classes, softmax(r.logits, m.temperature), crop)
  const verdict = judge(own, crop, m.thresholds, !!issue)
  const k = m.classes.indexOf(verdict.ranked[0].id)
  const cells = r.cams.length / m.classes.length
  const raw = Array.from(r.cams.slice(k * cells, (k + 1) * cells), (v) => v > 0 && v < Infinity ? v : 0)
  const max = Math.max(...raw, 1e-6)
  return { kind: 'ok', verdict, mass: own.mass, soft: !!issue, cam: raw.map((v) => Math.round((v / max) * 100) / 100) }
}

export async function openPhoto(file: Blob): Promise<ImageBitmap> {
  return createImageBitmap(file, { imageOrientation: 'from-image' })
}

export function centreSquare(b: ImageBitmap, side = 640): HTMLCanvasElement {
  const c = document.createElement('canvas'); c.width = c.height = side
  const s = Math.min(b.width, b.height)
  c.getContext('2d')!.drawImage(b, (b.width - s) / 2, (b.height - s) / 2, s, s, 0, 0, side, side)
  return c
}
