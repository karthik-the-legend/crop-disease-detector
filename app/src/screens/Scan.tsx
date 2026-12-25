import { useEffect, useRef, useState } from 'react'
import { Camera, Images, LayoutGrid } from 'lucide-react'
import { go } from '../App'
import { CROPS, ONLY_HEALTHY } from '../diseases'
import { useT } from '../i18n'
import type { QualityIssue } from '../decide'
import { check, openPhoto, type Outcome } from '../lib/engine'
import { getCheck, saveCheck, type Check } from '../lib/store'
import { Cropper } from './Cropper'
import { Many } from './Many'

const PICK = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
export const cropImg = (c: string) => `./ref/crop-${c.replace(/[^A-Za-z]/g, '')}.webp`

export function toCheck(o: Extract<Outcome, { kind: 'ok' }>, crop: string, square: HTMLCanvasElement, prev?: string): Check {
  const small = document.createElement('canvas'); small.width = small.height = 480
  small.getContext('2d')!.drawImage(square, 0, 0, 480, 480)
  return {
    id: crypto.randomUUID(), at: Date.now(), crop, status: o.verdict.status, ranked: o.verdict.ranked.slice(0, 4),
    cam: o.cam, photo: small.toDataURL('image/jpeg', 0.82), done: [], prev,
  }
}

export function Scan({ follow }: { follow?: string }) {
  const L = useT()
  const [crop, setCrop] = useState<string | null>(() => {
    const c = localStorage.getItem('crop')
    return c && PICK.includes(c) ? c : null
  })
  const [photo, setPhoto] = useState<ImageBitmap | null>(null)
  const [many, setMany] = useState<File[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<QualityIssue | 'badFile' | 'modelFail' | null>(null)
  const cam = useRef<HTMLInputElement>(null), gal = useRef<HTMLInputElement>(null), multi = useRef<HTMLInputElement>(null)

  useEffect(() => { if (follow) getCheck(follow).then((c) => c && setCrop(c.crop)) }, [follow])
  const pick = (c: string) => { setCrop(c); localStorage.setItem('crop', c) }

  async function open(f?: File) {
    if (!f) return
    setError(null)
    try { setPhoto(await openPhoto(f)) } catch { setPhoto(null); setError('badFile') }
  }
  async function run(square: HTMLCanvasElement) {
    if (!crop || busy) return
    setBusy(true); setError(null)
    try {
      const o = await check(square, crop)
      if (o.kind === 'issue') return setError(o.issue)
      const c = toCheck(o, crop, square, follow)
      await saveCheck(c).catch(() => undefined)
      sessionStorage.setItem('last', JSON.stringify(c))       // still shown if storage is full
      go(`result/${c.id}`, !!follow)
    } catch (e) { console.error(e); setError('modelFail') } finally { setBusy(false) }
  }

  const inputs = <>
    <input ref={cam} hidden type="file" accept="image/*" capture="environment" onChange={(e) => { open(e.target.files?.[0]); e.target.value = '' }} />
    <input ref={gal} hidden type="file" accept="image/*" data-testid="gallery" onChange={(e) => { open(e.target.files?.[0]); e.target.value = '' }} />
    <input ref={multi} hidden type="file" accept="image/*" multiple data-testid="many" onChange={(e) => { if (e.target.files?.length) setMany([...e.target.files].slice(0, 20)); e.target.value = '' }} />
  </>

  if (many && crop) return <Many files={many} crop={crop} close={() => setMany(null)} />
  if (photo && crop) return (
    <>
      {inputs}
      <Cropper photo={photo} busy={busy} error={error && L.t(error)} onCheck={run}
        onRetake={() => cam.current?.click()} onBack={() => { setPhoto(null); setError(null) }} />
    </>
  )

  return (
    <section className="scan">
      {inputs}
      <header className="lead"><h1>{L.t('whichCrop')}</h1><p>{L.t('whichCropHint')}</p></header>
      {error && <p className="alert" role="alert">{L.t(error)}</p>}
      <div className="crops" role="radiogroup" aria-label={L.t('whichCrop')}>
        {PICK.map((c) => (
          <label key={c} className="crop" data-crop={c}>
            <input type="radio" name="crop" checked={crop === c} onChange={() => pick(c)} />
            <img src={cropImg(c)} alt="" width="120" height="120" />
            <span>{L.crop(c)}</span>
          </label>
        ))}
      </div>
      <div className="dock" data-ready={!!crop}>
        <button className="go" disabled={!crop} onClick={() => cam.current?.click()}><Camera aria-hidden />{L.t('takePhoto')}</button>
        <button className="alt" disabled={!crop} onClick={() => gal.current?.click()}><Images aria-hidden />{L.t('gallery')}</button>
      </div>
      {!follow && (
        <button className="row" disabled={!crop} onClick={() => multi.current?.click()}>
          <LayoutGrid aria-hidden /><span><b>{L.t('many')}</b><small>{L.t('manyHint')}</small></span>
        </button>
      )}
    </section>
  )
}
