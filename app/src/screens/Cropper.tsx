import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Camera, ScanSearch } from 'lucide-react'
import { useT } from '../i18n'
import { nth } from '../motion'

const OUT = 640
interface P { photo: ImageBitmap; busy: boolean; error: string | null; onCheck: (c: HTMLCanvasElement) => void; onAnyway?: (c: HTMLCanvasElement) => void; onRetake: () => void; onBack: () => void }

/** A square window over the photo: drag to move, pinch / wheel / slider to zoom. */
export function Cropper({ photo, busy, error, onCheck, onAnyway, onRetake, onBack }: P) {
  const L = useT()
  const ref = useRef<HTMLCanvasElement>(null)
  const [v, setV] = useState({ z: 1, x: 0.5, y: 0.5 })
  const fingers = useRef(new Map<number, { x: number; y: number }>())
  useEffect(() => setV({ z: 1, x: 0.5, y: 0.5 }), [photo])

  const base = Math.min(photo.width, photo.height)
  const clamp = (n: { z: number; x: number; y: number }) => {
    const z = Math.min(5, Math.max(1, n.z)), hw = base / z / 2 / photo.width, hh = base / z / 2 / photo.height
    return { z, x: Math.min(1 - hw, Math.max(hw, n.x)), y: Math.min(1 - hh, Math.max(hh, n.y)) }
  }
  useEffect(() => {
    const s = base / v.z
    const x = ref.current!.getContext('2d')!
    x.imageSmoothingQuality = 'high'
    x.drawImage(photo, v.x * photo.width - s / 2, v.y * photo.height - s / 2, s, s, 0, 0, OUT, OUT)
  }, [v, photo, base])

  const move = (e: React.PointerEvent) => {
    const f = fingers.current, old = f.get(e.pointerId)
    if (!old || busy) return
    const now = { x: e.clientX, y: e.clientY }, view = ref.current!.clientWidth
    const other = [...f].find(([id]) => id !== e.pointerId)?.[1]
    const dist = (a: typeof now, b: typeof now) => Math.hypot(a.x - b.x, a.y - b.y)
    const k = other ? dist(now, other) / Math.max(1, dist(old, other)) : 1
    f.set(e.pointerId, now)
    setV((p) => clamp({
      z: p.z * k,
      x: p.x - ((now.x - old.x) / view) * (base / p.z / photo.width) / f.size,
      y: p.y - ((now.y - old.y) / view) * (base / p.z / photo.height) / f.size,
    }))
  }
  const lift = (e: React.PointerEvent) => fingers.current.delete(e.pointerId)
  const nudge = (e: React.KeyboardEvent) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]
    if (!d) return
    e.preventDefault()
    setV((p) => clamp({ z: p.z, x: p.x + d[0] * 0.05 / p.z, y: p.y + d[1] * 0.05 / p.z }))
  }

  return (
    <section className="fit" data-busy={busy}>
      <header className="bar"><button className="icon" onClick={onBack} aria-label={L.t('back')}><ArrowLeft /></button><h1>{L.t('fitLeaf')}</h1></header>
      <div className="frame" data-busy={busy}>
        <canvas ref={ref} width={OUT} height={OUT} tabIndex={0} role="img" aria-label={L.t('fitHint')} onKeyDown={nudge}
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY }) }}
          onPointerMove={move} onPointerUp={lift} onPointerCancel={lift}
          onWheel={(e) => { const k = Math.exp(-e.deltaY / 500); setV((p) => clamp({ ...p, z: p.z * k })) }} />
        <i /><i /><i /><i />
        {busy && <><div className="tint" /><div className="sweep" /></>}
      </div>
      <div className="fit-side r" style={nth(3)}>
        {busy && <p className="busy"><b>{L.t('checking')}</b><span><i /></span></p>}
        {error ? <div className="alert"><p role="alert">{error}</p>
          {onAnyway && !busy && <button className="text" onClick={() => onAnyway(ref.current!)}>{L.t('checkAnyway')}</button>}</div> : <p>{L.t('fitHint')}</p>}
        <label className="zoom"><span>{L.t('zoom')}</span>
          <input type="range" min="1" max="5" step="0.05" value={v.z} onChange={(e) => { const z = +e.target.value; setV((p) => clamp({ ...p, z })) }} /></label>
        <button className="go" disabled={busy} onClick={() => onCheck(ref.current!)} aria-live="polite">
          <ScanSearch aria-hidden />{L.t(busy ? 'checking' : 'check')}</button>
        <button className="alt" disabled={busy} onClick={onRetake}><Camera aria-hidden />{L.t('retake')}</button>
      </div>
    </section>
  )
}
