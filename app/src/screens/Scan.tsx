import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Camera, ChevronRight, CircleHelp, CloudSun, Images, LayoutGrid } from 'lucide-react'
import { go } from '../App'
import { CONDITIONS, CROPS, ONLY_HEALTHY } from '../diseases'
import { useT } from '../i18n'
import { judge, merge, type QualityIssue } from '../decide'
import { check, meta, openPhoto, type Outcome } from '../lib/engine'
import { allChecks, getCheck, saveCheck, type Check, type Leaf } from '../lib/store'
import { Cropper } from './Cropper'
import { Many } from './Many'
import { CallCard } from './Result'
import { Tips, TipsSheet } from './Tips'

const PICK = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
export const cropImg = (c: string) => `./ref/crop-${c.replace(/[^A-Za-z]/g, '')}.webp`
export const cropIcon = (c: string) => `./crops/${c.replace(/[^A-Za-z]/g, '')}.svg`
const DAY = 86_400_000

export function toCheck(o: Extract<Outcome, { kind: 'ok' }>, crop: string, square: HTMLCanvasElement, prev?: string): Check {
  const small = document.createElement('canvas'); small.width = small.height = 480
  small.getContext('2d')!.drawImage(square, 0, 0, 480, 480)
  return {
    id: crypto.randomUUID(), at: Date.now(), crop, status: o.verdict.status, ranked: o.verdict.ranked,
    cam: o.cam, photo: small.toDataURL('image/jpeg', 0.82), done: [], prev, mass: o.mass, soft: o.soft,
  }
}

export const leavesOf = (c: Check): Leaf[] => c.leaves ?? [{ ranked: c.ranked, mass: c.mass ?? 1, soft: c.soft, photo: c.photo }]

/** The newest sick plant checked 3 to 21 days ago and not looked at since. */
function due(list: Check[]) {
  const seen = new Set(list.map((c) => c.prev)), now = Date.now()
  return list.find((c) => !seen.has(c.id) && now - c.at > 3 * DAY && now - c.at < 21 * DAY &&
    (c.status === 'sure' || c.status === 'likely') && CONDITIONS[c.ranked[0].id].severity !== 'healthy')
}

/** `follow`: a later check of the same plant. `add`: another leaf of the plant just checked. */
export function Scan({ follow, add }: { follow?: string; add?: string }) {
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

  const [base, setBase] = useState<Check | null>(null)
  const [list, setList] = useState<Check[] | null>(null)
  const [missing, setMissing] = useState(false)
  const [sheet, setSheet] = useState(false)

  useEffect(() => {
    const id = follow ?? add
    if (id) getCheck(id).then((c) => { if (c) { setCrop(c.crop); setBase(c) } else go('', true) }, () => go('', true))
    else allChecks().then(setList, () => setList([]))
  }, [follow, add])
  const pick = (c: string) => { setCrop(c); localStorage.setItem('crop', c) }

  async function open(f?: File) {
    if (!f) return
    setError(null)
    try { setPhoto(await openPhoto(f)) } catch { setPhoto(null); setError('badFile') }
  }
  async function run(square: HTMLCanvasElement, anyway = false) {
    if (!crop || busy) return
    setBusy(true); setError(null)
    try {
      const o = await check(square, crop, anyway)
      if (o.kind === 'issue') return setError(o.issue)
      let c = toCheck(o, crop, square, follow)
      if (add && base) {
        const leaves = [...leavesOf(base), ...leavesOf(c)], both = merge(leaves)
        const v = judge(both, crop, (await meta()).thresholds, leaves.every((l) => l.soft))
        c = { ...base, ...both, leaves, status: v.status, soft: leaves.every((l) => l.soft) }
      }
      await saveCheck(c).catch(() => undefined)
      sessionStorage.setItem('last', JSON.stringify(c))       // still shown if storage is full
      go(`result/${c.id}`, !!(follow || add))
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
      <Cropper photo={photo} busy={busy} error={error && L.t(error)} onCheck={(c) => run(c)}
        onAnyway={error && error !== 'badFile' && error !== 'modelFail' ? (c) => run(c, true) : undefined}
        onRetake={() => cam.current?.click()} onBack={() => { setPhoto(null); setError(null) }} />
    </>
  )

  const shoot = <div className="dock" data-ready={!!crop}>
    <button className="go" disabled={!crop} onClick={() => { if (localStorage.getItem('tips')) cam.current?.click(); else setSheet(true) }}><Camera aria-hidden />{L.t('takePhoto')}</button>
    <button className="alt" disabled={!crop} onClick={() => gal.current?.click()}><Images aria-hidden />{L.t('gallery')}</button>
  </div>

  if (add) return base && (
    <section className="scan add">
      {inputs}
      <header className="bar"><button className="icon" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft /></button><h1>{L.t('addLeaf')}</h1></header>
      {error && <p className="alert" role="alert">{L.t(error)}</p>}
      <p>{L.t('addLeafHint')}</p>
      <h2>{L.t('leavesUsed')}: {leavesOf(base).length}</h2>
      <div className="strip">{leavesOf(base).map((l, i) => <img key={i} src={l.photo} alt="" width="72" height="72" />)}</div>
      {shoot}
    </section>
  )

  const old = list && due(list)
  return (
    <section className="scan">
      {inputs}
      <header className="lead"><h1>{L.t('whichCrop')}</h1><p>{L.t('whichCropHint')}</p></header>
      {error && <p className="alert" role="alert">{L.t(error)}</p>}
      {old && !follow && <a className="again" href={`#/scan/${old.id}`}><img src={old.photo} alt="" width="64" height="64" />
        <span><b>{L.t('again')}</b><small>{L.crop(old.crop)}: {L.name(old.ranked[0].id)}, {L.date(old.at)}</small></span><ChevronRight aria-hidden /></a>}
      <div className="crops" role="radiogroup" aria-label={L.t('whichCrop')}>
        {PICK.map((c) => (
          <label key={c} className="crop" data-crop={c}>
            <input type="radio" name="crop" checked={crop === c} onChange={() => pick(c)} />
            <span className="pic"><img src={cropImg(c)} alt="" width="120" height="120" /><img className="fruit" src={cropIcon(c)} alt="" width="40" height="40" /></span>
            <span>{L.crop(c)}</span>
          </label>
        ))}
      </div>
      {shoot}
      {!follow && (
        <button className="row" disabled={!crop} onClick={() => multi.current?.click()}>
          <LayoutGrid aria-hidden /><span><b>{L.t('many')}</b><small>{L.t('manyHint')}</small></span>
        </button>
      )}
      <button className="row" aria-expanded={missing} onClick={() => setMissing(!missing)}><CircleHelp aria-hidden /><span><b>{L.t('notListed')}</b></span></button>
      {missing && <div className="missing"><p>{L.t('notListedText')}</p><CallCard /></div>}
      <a className="row" href="#/weather"><CloudSun aria-hidden /><span><b>{L.t('spray')}</b><small>{L.t('sprayHint')}</small></span></a>
      <Tips />
      {sheet && <TipsSheet close={() => { localStorage.setItem('tips', '1'); setSheet(false) }} shoot={() => cam.current?.click()} />}
    </section>
  )
}
