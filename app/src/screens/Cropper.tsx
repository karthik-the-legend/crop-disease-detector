import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { Camera, ScanSearch } from 'lucide-react'
import type { QualityIssue } from '../decide'
import { useT } from '../i18n'
import { inspect } from '../lib/engine'
import { hush, speak } from '../lib/platform'
import { Bar, Checks } from '../ui'
import { voiceOn } from './Camera'

const OUT = 640
interface P { photo: ImageBitmap; start?: number; crop: string; busy: string | null; error: string | null; onCheck: (c: HTMLCanvasElement) => void; onAnyway?: (c: HTMLCanvasElement) => void; onRetake: () => void; onBack: () => void }

/** A square window over the photo: drag to move, pinch / wheel / slider to zoom. */
export function Cropper({ photo, start = 1, crop, busy, error, onCheck, onAnyway, onRetake, onBack }: P) {
  const L = useT()
  const ref = useRef<HTMLCanvasElement>(null)
  const [v, setV] = useState({ z: start, x: 0.5, y: 0.5 })
  const fingers = useRef(new Map<number, { x: number; y: number }>())
  useEffect(() => setV({ z: start, x: 0.5, y: 0.5 }), [photo, start])

  const [see, setSee] = useState<QualityIssue | 'good' | null>(null)
  const base = Math.min(photo.width, photo.height)
  const clamp = (n: { z: number; x: number; y: number }) => {
    const z = Math.min(5, Math.max(1, n.z)), hw = base / z / 2 / photo.width, hh = base / z / 2 / photo.height
    return { z, x: Math.min(1 - hw, Math.max(hw, n.x)), y: Math.min(1 - hh, Math.max(hh, n.y)) }
  }
  /** Quick while a finger moves it. Always at full quality before it is judged or checked. */
  const draw = (best: boolean) => {
    const s = base / v.z
    const x = ref.current!.getContext('2d')!
    x.imageSmoothingQuality = best ? 'high' : 'low'
    x.drawImage(photo, v.x * photo.width - s / 2, v.y * photo.height - s / 2, s, s, 0, 0, OUT, OUT)
  }
  const best = () => { draw(true); return ref.current! }
  useEffect(() => {
    draw(false)
    const id = setTimeout(() => ref.current && !fingers.current.size && setSee(inspect(best()) ?? 'good'), 250)      // the picture as it will be checked
    return () => clearTimeout(id)
  }, [v, photo, base])
  useEffect(() => { if (error && voiceOn()) speak(error, L.bcp); return hush }, [error, L.bcp])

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
  const lift = (e: React.PointerEvent) => { if (fingers.current.delete(e.pointerId)) setV((p) => ({ ...p })) }
  const nudge = (e: React.KeyboardEvent) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]
    if (!d) return
    e.preventDefault()
    setV((p) => clamp({ z: p.z, x: p.x + d[0] * 0.05 / p.z, y: p.y + d[1] * 0.05 / p.z }))
  }

  return (
    <section className="fit" aria-busy={!!busy}>
      <Bar title={<>{L.t('fitLeaf')} <small>{L.crop(crop)}</small></>} back={onBack} />
      <div className="frame">
        <canvas ref={ref} width={OUT} height={OUT} tabIndex={0} role="img" aria-label={L.t('fitHint')} onKeyDown={nudge}
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY }) }}
          onPointerMove={move} onPointerUp={lift} onPointerCancel={lift}
          onWheel={(e) => { const k = Math.exp(-e.deltaY / 500); setV((p) => clamp({ ...p, z: p.z * k })) }} />
        <div className="leafframe" aria-hidden><i /><i /><i /><i /></div>
        {busy && <div className="sweep" />}
      </div>
      <div className="fit-side">
        <div role="status">{busy && <p className="busy"><b>{busy}</b><progress aria-label={busy} /></p>}</div>
        {!busy && <Checks see={see} />}
        {error ? <div className="alert"><p role="alert">{error}</p>
          {onAnyway && !busy && <><button className="text" onClick={() => onAnyway(best())}>{L.t('checkAnyway')}</button><small>{L.t('anywayNote')}</small></>}</div> : !busy && <p role="status">{L.t(see && see !== 'good' ? see : 'fitHint')}</p>}
        <label className="zoom"><span>{L.t('zoom')}</span>
          <input type="range" min="1" max="5" step="0.05" value={v.z} disabled={!!busy} style={{ '--p': `${(v.z - 1) * 25}%` } as CSSProperties} onChange={(e) => { const z = +e.target.value; setV((p) => clamp({ ...p, z })) }} /></label>
        <div className="dock"><button className="go" disabled={!!busy} onClick={() => onCheck(best())}><ScanSearch aria-hidden />{L.t('check')}</button>
          <button className="alt" disabled={!!busy} onClick={onRetake}><Camera aria-hidden />{L.t('retake')}</button></div>
      </div>
    </section>
  )
}
