import { useEffect, useRef, useState } from 'react'
import { Camera as Cam, Check as Tick, CircleHelp, Images, LayoutGrid } from 'lucide-react'
import { go } from '../App'
import { CONDITIONS, CROPS, ONLY_HEALTHY } from '../diseases'
import { useT } from '../i18n'
import { judge, merge, type QualityIssue } from '../decide'
import { check, meta, openPhoto, ready, type Outcome } from '../lib/engine'
import { getCheck, saveCheck, type Check, type Leaf } from '../lib/store'
import { nth } from '../motion'
import { Bar, CallCard, plantPic, Seek } from '../ui'
import { Camera } from './Camera'
import { Cropper } from './Cropper'
import { Many } from './Many'
import { Tips, TipsSheet } from './Tips'

export const PICK = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
export const DAY = 86_400_000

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
export function due(list: Check[]) {
  const seen = new Set(list.map((c) => c.prev)), now = Date.now()
  return list.find((c) => !seen.has(c.id) && now - c.at > 3 * DAY && now - c.at < 21 * DAY &&
    (c.status === 'sure' || c.status === 'likely') && CONDITIONS[c.ranked[0].id].severity !== 'healthy')
}


export const savedCrop = () => { const c = localStorage.getItem('crop'); return c && PICK.includes(c) ? c : null }
const recent = (): string[] => (JSON.parse(localStorage.getItem('recent') ?? '[]') as string[]).filter((c) => PICK.includes(c))

/** Crops in one line, to narrow a list. With `all`, the first choice is every crop. */
export function CropChips({ value, set, of = PICK, all }: { value: string; set: (c: string) => void; of?: string[]; all?: boolean }) {
  const L = useT()
  return <div className="chips" role="group" aria-label={L.t('crops')}>
    {all && <button aria-pressed={!value} onClick={() => set('')}>{L.t('all')}</button>}
    {of.map((c) => <button key={c} aria-pressed={value === c} onClick={() => set(c)}><img src={plantPic(c, 'small')} alt="" width="32" height="32" loading="lazy" />{L.crop(c)}</button>)}</div>
}

/** `follow`: a later check of the same plant. `add`: another leaf of the plant just checked. `now`: open the camera at once. */
export function Scan({ follow, add, now }: { follow?: string; add?: string; now?: boolean }) {
  const L = useT()
  const [crop, setCrop] = useState<string | null>(savedCrop)
  const [photo, setPhoto] = useState<{ b: ImageBitmap; z: number } | null>(null)
  const [many, setMany] = useState<File[] | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<QualityIssue | 'badFile' | 'modelFail' | null>(null)
  const cam = useRef<HTMLInputElement>(null), gal = useRef<HTMLInputElement>(null), multi = useRef<HTMLInputElement>(null)
  const [base, setBase] = useState<Check | null>(null)
  const [missing, setMissing] = useState(false), [find, setFind] = useState('')
  const [sheet, setSheet] = useState(() => !!now && !!savedCrop() && !localStorage.getItem('tips'))
  const [live, setLive] = useState(() => !!now && !!savedCrop() && !!localStorage.getItem('tips'))
  const [last] = useState(recent)

  useEffect(() => {
    const id = follow ?? add
    if (id) getCheck(id).then((c) => { if (c) { setCrop(c.crop); setBase(c) } else go('', true) }, () => go('', true))
  }, [follow, add])
  useEffect(() => () => photo?.b.close(), [photo])       // a phone photo takes 40 MB and more once opened
  const pick = (c: string) => { setCrop(c); setError(null); localStorage.setItem('crop', c) }

  async function open(f?: File) {
    if (!f) return
    setError(null); setLive(false)
    try { setPhoto({ b: await openPhoto(f), z: 1 }) } catch { setPhoto(null); setError('badFile') }
  }
  async function run(square: HTMLCanvasElement, anyway = false) {
    if (!crop || busy) return
    setBusy(L.t(ready ? 'checking' : 'loading')); setError(null)
    try {
      const o = await check(square, crop, anyway)
      if (o.kind === 'issue') return setError(o.issue)
      let c = toCheck(o, crop, square, follow)
      if (add && base) {
        const leaves = [...leavesOf(base), ...leavesOf(c)], both = merge(leaves)
        const v = judge(both, crop, (await meta()).thresholds, leaves.every((l) => l.soft))
        c = { ...base, ...both, leaves, status: v.status, soft: leaves.every((l) => l.soft) }
      }
      await saveCheck(c).then(() => navigator.storage?.persist?.()).catch(() => undefined)       // ask the browser not to clear the farmer's records
      try { sessionStorage.setItem('last', JSON.stringify(c)) } catch { /* full */ }       // still shown if storage is full
      localStorage.setItem('recent', JSON.stringify([crop, ...recent().filter((x) => x !== crop)].slice(0, 3)))
      go(`result/${c.id}`, !!(follow || add))
    } catch (e) { console.error(e); setError('modelFail') } finally { setBusy(null) }
  }
  const shootNow = () => { setError(null); setPhoto(null); setLive(true) }

  const inputs = <>
    <input ref={cam} hidden type="file" accept="image/*" capture="environment" data-testid="phone" onChange={(e) => { open(e.target.files?.[0]); e.target.value = '' }} />
    <input ref={gal} hidden type="file" accept="image/*" data-testid="gallery" onChange={(e) => { open(e.target.files?.[0]); e.target.value = '' }} />
    <input ref={multi} hidden type="file" accept="image/*" multiple data-testid="many" onChange={(e) => { if (e.target.files?.length) setMany([...e.target.files].slice(0, 20)); e.target.value = '' }} />
  </>

  if (many && crop) return <Many files={many} crop={crop} close={() => setMany(null)} />
  if (live && crop) return <>{inputs}<Camera crop={crop} got={(b, z) => { setLive(false); setPhoto({ b, z }) }} gallery={() => gal.current?.click()} phone={() => cam.current?.click()} close={() => setLive(false)} /></>
  if (photo && crop) return <>{inputs}
    <Cropper photo={photo.b} start={photo.z} crop={crop} busy={busy} error={error && L.t(error)} onCheck={(c) => run(c)}
      onAnyway={error && error !== 'badFile' && error !== 'modelFail' ? (c) => run(c, true) : undefined}
      onRetake={shootNow} onBack={() => { setPhoto(null); setError(null) }} /></>

  const seen = () => { localStorage.setItem('tips', '1'); setSheet(false) }
  const tips = sheet && <TipsSheet close={seen} shoot={() => { seen(); shootNow() }} />
  const wrong = error && <p className="alert" role="alert">{L.t(error)}</p>
  const shoot = <div className="dock">{wrong}
    {crop && !add && <p role="status"><img src={plantPic(crop, 'small')} alt="" width="32" height="32" />{L.crop(crop)}</p>}
    <button className="go" disabled={!crop} onClick={() => { if (localStorage.getItem('tips')) shootNow(); else setSheet(true) }}><Cam aria-hidden />{L.t('takePhoto')}</button>
    <button className="alt" disabled={!crop} onClick={() => gal.current?.click()}><Images aria-hidden />{L.t('gallery')}</button>
  </div>

  if (add) return base && (
    <section className="scan add">
      {inputs}<Bar title={L.t('addLeaf')} />
      <p>{L.t('addLeafHint')}</p>
      <h2>{L.t('leavesUsed')}: {leavesOf(base).length}</h2>
      <div className="strip">{leavesOf(base).map((l, i) => <img key={i} src={l.photo} alt="" width="72" height="72" />)}</div>
      {shoot}{tips}
    </section>
  )

  const q = find.trim().toLowerCase(), hit = PICK.filter((c) => !q || CROPS[c].some((n) => n.toLowerCase().includes(q)))
  const card = (c: string, k: number, group: string) => <label key={c} className="crop r" style={nth(Math.min(k, 8))} data-crop={group === 'crop' ? c : undefined}>
    <input type="radio" name={group} checked={crop === c} onChange={() => pick(c)} /><img src={plantPic(c, 'small')} alt="" width="136" height="122" /><span>{L.crop(c)}</span><i aria-hidden><Tick /></i></label>
  return (
    <section className="scan">
      {inputs}
      <header className="head"><h1>{L.t('whichCrop')}</h1><p>{L.t('whichCropHint')}</p></header>
      <Seek value={find} set={setFind} label={L.t('searchCrop')} />
      {!q && last.length > 0 && <section className="stack"><h2>{L.t('recent')}</h2><div className="crops" role="radiogroup" aria-label={L.t('recent')}>{last.map((c, k) => card(c, k, 'recent'))}</div></section>}
      <section className="stack">{!q && last.length > 0 && <h2>{L.t('allCrops')}</h2>}
        <div className="crops" role="radiogroup" aria-label={L.t('whichCrop')}>{hit.map((c, k) => card(c, k, 'crop'))}</div>
        {!hit.length && <p role="status">{L.t('nothing')}. {L.t('notListedText')}</p>}</section>
      <div className="aside stack">{shoot}</div>
      {!follow && <button className="row" disabled={!crop} onClick={() => multi.current?.click()}><LayoutGrid aria-hidden /><span><b>{L.t('many')}</b><small>{L.t('manyHint')}</small></span></button>}
      <button className="row" aria-expanded={missing} onClick={() => setMissing(!missing)}><CircleHelp aria-hidden /><span><b>{L.t('notListed')}</b></span></button>
      {missing && <div className="missing"><p>{L.t('notListedText')}</p><CallCard /></div>}
      <Tips />{tips}
    </section>
  )
}
