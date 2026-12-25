import * as ort from 'onnxruntime-web/wasm'
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

ort.env.wasm.wasmPaths = { wasm: new URL(wasm, import.meta.url).href }
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1

let session: Promise<ort.InferenceSession> | null = null
const load = (url: string) =>
  (session ??= fetch(url)
    .then((r) => { if (!r.ok) throw new Error(`model ${r.status}`); return r.arrayBuffer() })
    .then((b) => ort.InferenceSession.create(b, { executionProviders: ['wasm'] }))
    .catch((e) => { session = null; throw e }))

self.onmessage = async (ev: MessageEvent<{ id: number; url: string; input?: Float32Array; size: number }>) => {
  const { id, url, input, size } = ev.data
  try {
    const s = await load(url)
    if (!input) return self.postMessage({ id })
    const out = await s.run({ input: new ort.Tensor('float32', input, [1, 3, size, size]) })
    self.postMessage({ id, logits: out.logits.data as Float32Array, cams: out.cams.data as Float32Array })
  } catch (e) {
    self.postMessage({ id, error: String(e) })
  }
}
