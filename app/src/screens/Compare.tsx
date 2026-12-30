import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { X } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { Pane, Seg, ZoomBar } from '../ui'
import { refImg } from './Result'

export type Mode = 'leaf' | 'example' | 'both' | 'heat'
interface P { photo: string; ids: string[]; cam?: number[]; start: Mode; close: () => void }

/** The farmer's photo beside verified example photos, and where the model looked. Neither photo is altered; the colours are a separate layer. */
export function Compare({ photo, ids, cam, start, close }: P) {
  const L = useT(), ref = useRef<HTMLDialogElement>(null), [mode, setMode] = useState<Mode>(start), [z, setZ] = useState(1), [much, setMuch] = useState(75), [id, setId] = useState(ids[0])
  useEffect(() => { ref.current!.showModal() }, [])
  const modes: [Mode, string][] = [['leaf', L.t('yourLeaf')]]
  if (id) modes.push(['example', L.t('example')], ['both', L.t('sideBySide')])
  if (cam) modes.push(['heat', L.t('focus')])
  const eg = mode === 'example' || mode === 'both'
  return (
    <dialog ref={ref} className="zoomer" aria-labelledby="cmp" onClose={close}>
      <header className="bar"><button className="icon" onClick={() => ref.current!.close()} aria-label={L.t('close')}><X aria-hidden /></button><h2 id="cmp">{L.t('compare')}</h2></header>
      <div className="panes">
        {mode !== 'example' && <Pane key="mine" src={photo} alt={L.t('yourLeaf')} tag={L.t('yourLeaf')} z={z} setZ={setZ}>{mode === 'heat' && cam && <Heat cam={cam} much={much} />}</Pane>}
        {eg && <Pane key={id} src={refImg(id)} alt={`${L.t('example')}: ${L.name(id)}`} tag={`${L.t('example')}: ${L.name(id)}`} z={z} setZ={setZ} />}
      </div>
      <div className="under">
        {eg && ids.length > 1 && <div className="parts" role="group" aria-label={L.t('other')}>{ids.map((k) => <button key={k} className="chip" aria-pressed={k === id} onClick={() => setId(k)}>{L.name(k)}</button>)}</div>}
        {eg && <p><b>{L.t('lookFor')}: </b>{L.pick(CONDITIONS[id].sign)}</p>}
        {mode === 'heat' && <><p>{L.t('heatNote')} {L.t('focusNote')}</p>
          <label className="zoom"><span>{L.t('strength')}</span><input type="range" min="10" max="100" value={much} style={{ '--p': `${(much - 10) / .9}%` } as CSSProperties} onChange={(e) => setMuch(+e.target.value)} /></label></>}
        <ZoomBar z={z} setZ={setZ} />
        {modes.length > 1 && <Seg label={L.t('compare')} value={mode} set={setMode} of={modes} />}
      </div>
    </dialog>
  )
}

/** Class activation map, drawn by the browser's own image smoothing. */
function Heat({ cam, much }: { cam: number[]; much: number }) {
  const n = Math.round(Math.sqrt(cam.length))
  const draw = (c: HTMLCanvasElement | null) => {
    const x = c?.getContext('2d')
    if (!x) return
    const im = x.createImageData(n, n)
    cam.forEach((v, i) => im.data.set([255, 200 - 140 * v, 30, 235 * v], i * 4))
    x.putImageData(im, 0, 0)
  }
  return <canvas className="heat" ref={draw} width={n} height={n} style={{ opacity: much / 100 }} aria-hidden />
}
