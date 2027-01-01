import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { Expand, FlipHorizontal2, Leaf, RotateCcw, Sprout, Wind } from 'lucide-react'
import { CONDITIONS, CROPS, cropOf } from '../diseases'
import { useT } from '../i18n'
import type { Plant3D, Spot } from '../lib/botany'
import { busy } from '../lib/engine'
import type { grower } from '../lib/grow'
import { still } from '../motion'
import type { Key } from '../strings'
import { Bar, plantPic, Seg } from '../ui'
import { refImg } from './Result'
import { CropChips } from './Scan'

const TURN = Math.PI * 2, HOME = { yaw: -.35, pitch: 0, zoom: 1 }, CALM = 14
const PARTS: [Spot, Key][] = [['tip', 'partTip'], ['edge', 'partEdge'], ['midrib', 'partMidrib'], ['vein', 'partVein'], ['stalk', 'partStalk']]
/** Turn a drawing of the crop round and look closely at its leaf. Draws only while something moves; the breeze rests by itself. Without WebGL the still picture remains. */
export function Explore({ id }: { id: string }) {
  const L = useT(), [crop, setCrop] = useState(id in CROPS ? id : 'Cotton'), [part, setPart] = useState<'plant' | 'leaf'>('plant'), [spot, setSpot] = useState<Spot | null>(null)
  const box = useRef<HTMLDivElement>(null), cv = useRef<HTMLCanvasElement>(null), pin = useRef<HTMLSpanElement>(null), f = useRef(new Map<number, { x: number; y: number }>())
  const live = useRef({ p: null as Plant3D | null, g: null as ReturnType<typeof grower> | null, wake: () => {} }), aim = useRef({ ...HOME, spot: null as Spot | null, wind: false, jump: true })
  const [can, setCan] = useState<boolean | null>(null), [ready, setReady] = useState(false), [v, setV] = useState(HOME), [wind, setWind] = useState(() => !still())
  const home = { ...HOME, yaw: part === 'leaf' ? 0 : HOME.yaw }

  useEffect(() => {
    let raf = 0, gone = false, p: Plant3D | null = null, ok = (_: number) => true, last = 0, t = 0, blow = 0, until = 0
    const now = { ...HOME, at: null as [number, number, number] | null }
    const step = (ms: number) => {
      raf = 0; if (!p || gone || document.hidden) return
      if (ms - last < 30) { raf = requestAnimationFrame(step); return }
      const d = Math.min(.1, (ms - last) / 1000), a = aim.current, to = (a.spot && p.spots[a.spot]) || p.mid, k = a.jump || still() ? 1 : 1 - Math.exp(-d * 9)
      if (!ok(ms)) until = 0 // too slow even at its lightest: no breeze, still turns
      last = ms; t += d; let far = 0; const go = (x: number, y: number) => { far = Math.max(far, Math.abs(y - x)); return x + (y - x) * k }
      now.yaw = go(now.yaw, a.yaw); now.pitch = go(now.pitch, a.pitch); now.zoom = go(now.zoom, a.zoom); const o = now.at ?? to; now.at = a.jump ? to : [go(o[0], to[0]), go(o[1], to[1]), go(o[2], to[2])]
      a.jump = false; blow += ((a.wind && t < until && !busy() ? 1 : 0) - blow) * Math.min(1, d * 1.5)
      p.size(); p.view = { ...now, at: now.at }; p.draw(t, blow)
      const s = a.spot && p.spots[a.spot]; if (pin.current && s) { const [x, y] = p.place(s), w = cv.current!; pin.current.style.transform = `translate(${x * w.clientWidth}px, ${y * w.clientHeight}px)` }
      if (far > .0008 || blow > .01 || (a.wind && t < until)) raf = requestAnimationFrame(step)
    }
    const wake = () => { until = t + CALM; if (!raf && p) { last = performance.now() - 40; raf = requestAnimationFrame(step) } }
    Promise.all([import('../lib/botany'), import('../lib/grow')]).then(async ([m, w]) => {
      if (!gone) await m.prepare(cv.current!)
      if (gone) return
      p = m.plant3d(cv.current!); live.current = { p, g: p && w.grower(), wake }; if (p) ok = m.pace(p); setCan(p ? null : false); setReady(!!p)
    }, () => setCan(false))
    const lost = () => { p = null; setCan(false) }, c = cv.current!; c.addEventListener('webglcontextlost', lost); document.addEventListener('visibilitychange', wake)
    const o = new ResizeObserver(wake); o.observe(box.current!)
    return () => { gone = true; cancelAnimationFrame(raf); c.removeEventListener('webglcontextlost', lost); document.removeEventListener('visibilitychange', wake); o.disconnect(); p?.end(); live.current.g?.end(); live.current = { p: null, g: null, wake: () => {} } }
  }, [])
  useEffect(() => {
    if (!ready || can === false) return
    let old = false; setSpot(null); setV({ ...home })
    live.current.g!.get(crop, part === 'leaf').then((d) => { const { p, wake } = live.current; if (old || !p) return; p.put(d); aim.current.jump = true; setCan(true); wake() })
    return () => { old = true }
  }, [ready, crop, part])
  useEffect(() => { Object.assign(aim.current, v, { spot, wind }); live.current.wake() }, [v, spot, wind])

  const turn = (yaw: number, pitch = 0, k = 1) => setV((o) => ({ yaw: o.yaw + yaw, pitch: Math.min(1.2, Math.max(-.7, o.pitch + pitch)), zoom: Math.min(3.5, Math.max(.8, o.zoom * k)) }))
  const move = (e: React.PointerEvent) => {
    const old = f.current.get(e.pointerId); if (!old) return
    const now = { x: e.clientX, y: e.clientY }, o = [...f.current].find(([k]) => k !== e.pointerId)?.[1], d = (a: typeof now, b: typeof now) => Math.hypot(a.x - b.x, a.y - b.y)
    f.current.set(e.pointerId, now); turn(o ? 0 : (now.x - old.x) / 130, o ? 0 : (now.y - old.y) / 220, o ? d(now, o) / Math.max(1, d(old, o)) : 1)
  }
  const up = (e: React.PointerEvent) => f.current.delete(e.pointerId)
  const key = (e: React.KeyboardEvent) => { if ((e.target as Element).closest('button')) return; const k = { ArrowLeft: [-.25, 0], ArrowRight: [.25, 0], ArrowUp: [0, -.15], ArrowDown: [0, .15] }[e.key]; if (k) { e.preventDefault(); turn(k[0], k[1]) } else if (e.key === '+' || e.key === '=') turn(0, 0, 1.2); else if (e.key === '-') turn(0, 0, 1 / 1.2) }
  const angle = ((v.yaw % TURN) + TURN) % TURN, front = Math.cos(angle - home.yaw) > 0
  const look = (s: Spot) => { const off = spot === s; setSpot(off ? null : s); setV((o) => ({ ...o, yaw: front ? home.yaw : home.yaw + Math.PI, pitch: 0, zoom: off ? 1 : 2.3 })) }
  const photos = Object.keys(CONDITIONS).filter((d) => cropOf(d) === crop).sort((a, b) => +b.endsWith('healthy') - +a.endsWith('healthy'))
  return (
    <section className="explore">
      <Bar title={L.t('explore')} />
      <div className="turn" ref={box} tabIndex={0} role="application" aria-label={`${L.crop(crop)}. ${L.t('dragHint')}`} onKeyDown={key} onWheel={(e) => turn(0, 0, Math.exp(-e.deltaY / 600))}
        onPointerDown={(e) => { if ((e.target as Element).closest('button')) return; e.currentTarget.setPointerCapture(e.pointerId); f.current.set(e.pointerId, { x: e.clientX, y: e.clientY }) }} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        <div className={`plant${can ? ' live' : ''}`}><img src={plantPic(crop, part === 'leaf' ? 'leaf' : '')} alt={`${L.crop(crop)}. ${L.t('drawing')}`} /><canvas ref={cv} aria-hidden />
          {can && spot && <span className="pin" ref={pin}><b>{L.t(PARTS.find(([s]) => s === spot)![1])}</b></span>}</div>
        {can && <button className="icon wind" aria-pressed={wind} aria-label={L.t('breeze')} onClick={() => setWind(!wind)}><Wind aria-hidden /></button>}
        {document.fullscreenEnabled && can && <button className="icon" aria-label={L.t('full')} onClick={() => document.fullscreenElement ? document.exitFullscreen() : box.current!.requestFullscreen()}><Expand aria-hidden /></button>}
      </div>
      <div className="ctl">
        <CropChips value={crop} set={(c) => { if (c) setCrop(c) }} />
        <Seg label={L.t('explore')} value={part} set={setPart} of={[['plant', L.t('wholePlant')], ['leaf', L.t('leafOnly')]]} />
        {can && part === 'leaf' && <><h2>{L.t('leafParts')}</h2><div className="parts" role="group" aria-label={L.t('leafParts')}>{PARTS.map(([s, k]) => <button key={s} className="chip" aria-pressed={spot === s} onClick={() => look(s)}>{L.t(k)}</button>)}</div></>}
        {can && <><label className="zoom"><span>{L.t('zoom')}</span><input type="range" min=".8" max="3.5" step=".05" value={v.zoom} style={{ '--p': `${(v.zoom - .8) / 2.7 * 100}%` } as CSSProperties} onChange={(e) => { const zoom = +e.target.value; setV((o) => ({ ...o, zoom })) }} /></label>
          <div className="two"><button className="alt" onClick={() => setV((o) => ({ ...o, yaw: home.yaw + (front ? Math.PI : 0) }))}><FlipHorizontal2 aria-hidden />{L.t(front ? 'reverse' : 'front')}</button>
            <button className="alt" onClick={() => { setSpot(null); setV({ ...home }) }}><RotateCcw aria-hidden />{L.t('reset')}</button></div>
          <p className="note">{L.t('dragHint')}</p></>}
        <p className="note facts">{part === 'leaf' ? <Leaf aria-hidden /> : <Sprout aria-hidden />}{L.t('drawing')}</p>
        {part === 'leaf' && <><h2>{L.t('realPhotos')}</h2><ul className="photos">{photos.map((d) => { const inside = <><img src={refImg(d)} alt="" width="200" height="200" loading="lazy" /><span>{L.name(d)}</span></>; return <li key={d}>{d.endsWith('healthy') ? inside : <a href={`#/guide/${encodeURIComponent(d)}`}>{inside}</a>}</li> })}</ul></>}
      </div>
    </section>
  )
}
