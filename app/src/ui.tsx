// The pieces most screens share.
import { useEffect, useRef, useState, type CSSProperties, type Dispatch, type ReactNode, type SetStateAction } from 'react'
import { ArrowLeft, Check as Tick, Minus, Phone, Search, Square, Volume2, X } from 'lucide-react'
import type { QualityIssue } from './decide'
import { useT } from './i18n'
import type { Plant3D } from './lib/botany'
import { busy } from './lib/engine'
import { hush, speak } from './lib/platform'
import { still } from './motion'

declare global { const __APP__: string }
/** `small`: trimmed, for cards and chips. */
export const plantPic = (crop: string, kind: '' | 'leaf' | 'small' = '') => `./botany/${crop.replace(/[^A-Za-z]/g, '')}${kind && `-${kind}`}.webp`

export function Bar({ title, back = () => history.back(), children }: { title: ReactNode; back?: () => void; children?: ReactNode }) {
  const L = useT()
  return <header className="bar"><button className="icon" onClick={back} aria-label={L.t('back')}><ArrowLeft aria-hidden /></button><h1>{title}</h1>{children}</header>
}

export function CallCard() {
  const L = useT()
  return <a className="call" href="tel:18001801551"><Phone aria-hidden /><span><b>{L.t('callTitle')}</b><strong>1800-180-1551</strong><small>{L.t('callText')}</small></span></a>
}

export function Seek({ value, set, label }: { value: string; set: (v: string) => void; label: string }) {
  return <div className="seek"><Search aria-hidden /><input type="search" value={value} onChange={(e) => set(e.target.value)} aria-label={label} placeholder={label} enterKeyHint="search" /></div>
}

/** One choice out of a few. */
export function Seg<V extends string>({ label, value, set, of }: { label: string; value: V; set: (v: V) => void; of: [V, ReactNode][] }) {
  return <div className="seg" role="group" aria-label={label}>{of.map(([v, text]) => <button key={v} aria-pressed={v === value} onClick={() => set(v)}>{text}</button>)}</div>
}

/** Read something aloud in the farmer's language, or say that this phone cannot. */
export function Listen({ text, className = 'alt' }: { text: () => string; className?: string }) {
  const L = useT(), [on, setOn] = useState(false), [mute, setMute] = useState(false), turn = useRef(0)
  useEffect(() => hush, [])
  const read = async () => {
    const me = ++turn.current
    if (on) { hush(); return setOn(false) }
    setOn(true); const said = await speak(text(), L.bcp)
    if (me === turn.current) { setMute(!said); setOn(false) }       // stopped by hand is not "no voice"
  }
  return <><button className={className} onClick={read}>{on ? <Square aria-hidden /> : <Volume2 aria-hidden />}{L.t(on ? 'stop' : 'listen')}</button>
    {mute && <p className="note" role="status">{L.t('noVoice')}</p>}</>
}

/** A question that must be answered before something is deleted. */
export function Confirm({ title, text, yes, act, close }: { title: string; text: string; yes: string; act: () => void; close: () => void }) {
  const L = useT(), ref = useRef<HTMLDialogElement>(null)
  useEffect(() => { ref.current!.showModal() }, [])
  return <dialog ref={ref} aria-labelledby="ask" onClose={close}><h2 id="ask">{title}</h2><p>{text}</p>
    <div className="acts"><button className="alt warnbtn" onClick={() => { act(); ref.current!.close() }}>{yes}</button><button className="go" autoFocus onClick={() => ref.current!.close()}>{L.t('cancel')}</button></div></dialog>
}

/** A photo to pinch, drag, wheel or move with the keys. The zoom belongs to the parent, so two panes can share it. */
export function Pane({ src, alt, tag, z, setZ, children }: { src: string; alt: string; tag?: string; z: number; setZ: Dispatch<SetStateAction<number>>; children?: ReactNode }) {
  const [p, setP] = useState({ x: 0, y: 0 }), f = useRef(new Map<number, { x: number; y: number }>()), room = (z - 1) * 50
  const lim = (n: number) => Math.min(room, Math.max(-room, n)), by = (k: number) => setZ((v) => Math.min(6, Math.max(1, v * k)))
  const move = (e: React.PointerEvent) => {
    const old = f.current.get(e.pointerId); if (!old) return
    const now = { x: e.clientX, y: e.clientY }, o = [...f.current].find(([id]) => id !== e.pointerId)?.[1], w = e.currentTarget.firstElementChild!.clientWidth, d = (a: typeof now, b: typeof now) => Math.hypot(a.x - b.x, a.y - b.y)
    f.current.set(e.pointerId, now)
    if (o) by(d(now, o) / Math.max(1, d(old, o)))
    setP((q) => ({ x: lim(q.x + (now.x - old.x) / w * 100 / f.current.size), y: lim(q.y + (now.y - old.y) / w * 100 / f.current.size) }))
  }
  const up = (e: React.PointerEvent) => f.current.delete(e.pointerId)
  const key = (e: React.KeyboardEvent) => {
    const d = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]
    if (e.key === '+' || e.key === '=') by(1.25); else if (e.key === '-') by(.8); else if (!d) return
    e.preventDefault(); if (d) setP((q) => ({ x: lim(q.x + d[0] * 12), y: lim(q.y + d[1] * 12) }))
  }
  return <div className="pane" role="img" aria-label={alt} tabIndex={0} onKeyDown={key} onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); f.current.set(e.pointerId, { x: e.clientX, y: e.clientY }) }}
    onPointerMove={move} onPointerUp={up} onPointerCancel={up} onWheel={(e) => by(Math.exp(-e.deltaY / 400))}>
    <div style={{ transform: `translate(${lim(p.x)}%, ${lim(p.y)}%) scale(${z})` }}><img src={src} alt="" draggable={false} />{children}</div>{tag && <b className="tagged">{tag}</b>}</div>
}
export function ZoomBar({ z, setZ }: { z: number; setZ: Dispatch<SetStateAction<number>> }) {
  return <label className="zoom"><span>{useT().t('zoom')}</span><input type="range" min="1" max="6" step=".1" value={z} style={{ '--p': `${(z - 1) * 20}%` } as CSSProperties} onChange={(e) => setZ(+e.target.value)} /></label>
}

/** One photo as large as the screen. */
export function Zoomer({ src, alt, close }: { src: string; alt: string; close: () => void }) {
  const L = useT(), ref = useRef<HTMLDialogElement>(null), [z, setZ] = useState(1)
  useEffect(() => { ref.current!.showModal() }, [])
  return <dialog ref={ref} className="zoomer" aria-label={alt} onClose={close}>
    <header className="bar"><button className="icon" onClick={() => ref.current!.close()} aria-label={L.t('close')}><X aria-hidden /></button><h2>{alt}</h2></header>
    <div className="panes"><Pane src={src} alt={alt} z={z} setZ={setZ} /></div><div className="under"><ZoomBar z={z} setZ={setZ} /></div></dialog>
}

/** What the photo test says, one sign each. It looks at light, then leaf, then sharpness, and stops at the first fault, so what comes after a fault is not known. */
export function Checks({ see }: { see: QualityIssue | 'far' | 'good' | null }) {
  const L = useT(), at = see === null ? -1 : see === 'good' ? 3 : see === 'dark' || see === 'bright' ? 0 : see === 'blurry' ? 2 : 1
  return <ul className="checks" aria-hidden>{[L.t('chkLight'), L.t('leafOnly'), L.t('chkSharp')].map((w, i) => { const s = i < at ? 'yes' : i === at ? 'no' : ''; return <li key={i} className={s}>{s === 'yes' ? <Tick /> : s ? <X /> : <Minus />}{w}</li> })}</ul>
}

/** The crop as a drawing. A still picture first; `alive` lets it stir in a breeze for a few seconds, if the phone can draw 3D and has nothing better to do. */
export function Plant({ crop, alive }: { crop: string; alive?: boolean }) {
  const L = useT(), cv = useRef<HTMLCanvasElement>(null), [live, setLive] = useState(false)
  useEffect(() => {
    setLive(false)
    if (!alive || still() || (navigator as { connection?: { saveData?: boolean } }).connection?.saveData) return
    let p: Plant3D | null = null, stop = () => {}, gone = false, t = 0
    const start = async () => {
      if (busy()) { t = window.setTimeout(start, 700); return } // the leaf model comes first
      const m = await import('./lib/botany').catch(() => null); if (!m || gone || !cv.current) return
      p = m.plant3d(cv.current); if (!p) return
      cv.current.addEventListener('webglcontextlost', () => setLive(false))
      p.show(crop); p.size(); p.view.yaw = -.35; stop = m.breeze(p, 10, { busy, first: () => setLive(true), done: () => setLive(false) })
    }
    t = window.setTimeout(start, 600)
    return () => { gone = true; clearTimeout(t); stop(); p?.end() }
  }, [crop, alive])
  return <div className={`plant${live ? ' live' : ''}`}><img src={plantPic(crop)} alt={alive ? `${L.crop(crop)}. ${L.t('drawing')}` : ''} width="560" height="560" />{alive && <canvas key={crop} ref={cv} aria-hidden />}</div>
}
