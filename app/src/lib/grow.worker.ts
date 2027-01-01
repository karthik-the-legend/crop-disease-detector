import { grow } from './botany'
self.onmessage = (e: MessageEvent<{ id: number; crop: string; leaf: boolean }>) => {
  try {
    const c = new OffscreenCanvas(1, 1), d = grow(e.data.crop, e.data.leaf, false, c), pic = c.transferToImageBitmap()
    self.postMessage({ id: e.data.id, d: { ...d, pic } }, { transfer: [d.V.buffer, d.I.buffer, pic] })
  } catch { self.postMessage({ id: e.data.id }) }
}
