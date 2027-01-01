import { grow, type Grown } from './botany'

/** Draws plants in the background, so the screen keeps answering the finger. Where the phone cannot, it is done in place. */
export function grower() {
  let w: Worker | null = null, n = 0; const wait = new Map<number, (d?: Grown) => void>(), here = (crop: string, leaf: boolean) => grow(crop, leaf, false, document.createElement('canvas'))
  const fail = () => { w?.terminate(); w = null; for (const f of wait.values()) f(); wait.clear() }
  try { if (typeof OffscreenCanvas !== 'undefined') { w = new Worker(new URL('./grow.worker.ts', import.meta.url), { type: 'module' }); w.onmessage = (e: MessageEvent<{ id: number; d?: Grown }>) => { wait.get(e.data.id)?.(e.data.d); wait.delete(e.data.id) }; w.onerror = fail } } catch { w = null }
  return {
    get: (crop: string, leaf: boolean) => new Promise<Grown>((ok) => { if (!w) return ok(here(crop, leaf)); const id = ++n; wait.set(id, (d) => ok(d ?? here(crop, leaf))); w.postMessage({ id, crop, leaf }) }),
    end: () => { w?.terminate(); w = null; wait.clear() },
  }
}
