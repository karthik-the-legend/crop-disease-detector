import { useEffect, useState } from 'react'
import { ArrowLeft, Camera, Check as Tick, CircleCheck, Clock, CloudSun, Eye, ExternalLink, Phone, Plus, Share2, Square, TriangleAlert, Volume2 } from 'lucide-react'
import { CONDITIONS, NO_HEALTHY, type Severity } from '../diseases'
import type { ActionId } from '../actions'
import { useT, type T } from '../i18n'
import { nth, Words } from '../motion'
import { adviceAvailable, getAdvice, hush, share, speak, type Advice } from '../lib/platform'
import { getCheck, saveCheck, type Check } from '../lib/store'
import { leavesOf } from './Scan'

export const refImg = (id: string) => `./ref/${id.replace(/[^A-Za-z_]/g, '')}.webp`
export const SPRAY = new Set<ActionId>(['fungicide', 'fungicideNow', 'copper', 'neem', 'hopper', 'magnesium'])
export const PV_ONLINE = (id: string) => !/^(Rice|Cotton)___/.test(id) && !id.endsWith('healthy')

export function Result({ id }: { id: string }) {
  const L = useT()
  const [c, setC] = useState<Check | null>(null)
  const [old, setOld] = useState<Check | null>(null)
  const [heat, setHeat] = useState(false)
  useEffect(() => {
    getCheck(id).catch(() => undefined).then(async (x) => {
      const last = JSON.parse(sessionStorage.getItem('last') ?? 'null') as Check | null
      const cur = x ?? (last?.id === id ? last : null)
      setC(cur)
      if (cur?.prev) setOld((await getCheck(cur.prev)) ?? null)
    })
    return hush
  }, [id])
  if (!c) return null

  const named = c.status === 'sure' || c.status === 'likely'
  const top = c.ranked[0].id, d = CONDITIONS[top]
  const ok = named && d.severity === 'healthy'
  const leaves = leavesOf(c), weak = c.status !== 'sure'
  const more = leaves.length < 6 && c.status !== 'wrongCrop' && <section className="more">
    <p>{L.t('addLeafHint')}</p>
    <a className={weak ? 'go' : 'alt'} href={`#/add/${c.id}`}><Plus aria-hidden />{L.t('addLeaf')}</a></section>
  const toggle = (a: string) => {
    const n = { ...c, done: c.done.includes(a) ? c.done.filter((x) => x !== a) : [...c.done, a] }
    setC(n); saveCheck(n).catch(() => undefined)
  }

  return (
    <article className="result">
      <header className="bar">
        <button className="icon" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft /></button>
        <span>{L.crop(c.crop)}, {L.date(c.at)}</span>
      </header>


      <div className="look">
        <div className="sq"><img src={c.photo} alt={L.t('yourLeaf')} />{heat && <Heat cam={c.cam} />}{named && !ok && <Pin cam={c.cam} />}</div>
        <div className="corners" aria-hidden><i /><i /><i /><i /></div>
        {named && !ok && <button className="seen" aria-pressed={heat} onClick={() => setHeat(!heat)}><Eye aria-hidden />{L.t('heat')}</button>}
      </div>

      {named ? <Verdict id={top} title={ok ? L.crop(c.crop) : L.name(top)} status={c.status as 'sure' | 'likely'} sign={L.pick(d.sign)} />
        : <div className="verdict-card unsure r"><h1>{c.status === 'unsure' ? L.t('unsureTitle') : L.t('wrongTitle', c.crop)}</h1>
          <p className="sign">{L.t(c.status === 'unsure' ? 'unsureText' : 'wrongText')}</p></div>}

      <div className="say">
        {heat && <p className="note strong">{L.t('heatNote')}</p>}
        {named && !ok && <div className="pair r" style={nth(6)}>
          <figure><img src={c.photo} alt="" /><figcaption>{L.t('yourLeaf')}</figcaption></figure>
          <figure><img src={refImg(top)} alt={`${L.t('example')}: ${L.name(top)}`} /><figcaption>{L.t('example')}</figcaption></figure></div>}
        {leaves.length > 1 && <div className="leaves"><b>{L.t('leavesUsed')}: {leaves.length}</b>
          <div className="strip">{leaves.map((l, i) => <img key={i} src={l.photo} alt="" width="56" height="56" />)}</div></div>}
        {named ? <>
          {NO_HEALTHY.has(c.crop) && <p className="note strong">{L.t('noHealthyNote', c.crop)}</p>}
          {c.soft && <p className="note strong">{L.t('softNote')}</p>}
          {weak && more}
          <Tools L={L} top={top} photo={c.photo} />
          <Steps title={L.t('doNow')} ids={d.now} done={c.done} toggle={toggle} />
          {!ok && d.now.some((a) => SPRAY.has(a)) && <a className="row" href="#/weather"><CloudSun aria-hidden /><span><b>{L.t('spray')}</b><small>{L.t('sprayHint')}</small></span></a>}
          {d.later.length > 0 && <Steps title={ok ? L.t('guide') : L.t('doLater')} ids={d.later} done={c.done} toggle={toggle} />}
        </> : more}

        {old && <section className="then"><h2>{L.t('before')}</h2>
          <a href={`#/result/${old.id}`}><img src={old.photo} alt="" width="84" height="84" />
            <span>{old.status === 'sure' || old.status === 'likely' ? L.name(old.ranked[0].id) : L.t('notSure')}<small>{L.date(old.at)}</small></span></a></section>}

        {!weak && more}
        <a className={weak && c.status !== 'wrongCrop' ? 'alt' : 'go'} href={c.status === 'wrongCrop' ? '#/check' : `#/scan/${c.id}`}><Camera aria-hidden />{L.t(named ? 'follow' : 'retake')}</a>

        {(c.status === 'unsure' || (named && !ok && c.ranked[1]?.p > 0.08)) && (
          <section className="others"><h2>{L.t('other')}</h2>
            <ul>{c.ranked.slice(named ? 1 : 0, 3).filter((r) => !named || r.p > 0.08).map((r) => (
              <li key={r.id}><a href={`#/guide/${encodeURIComponent(r.id)}`}><img src={refImg(r.id)} alt="" width="84" height="84" />
                <span><b>{L.name(r.id)}</b><small>{L.pick(CONDITIONS[r.id].sign)}</small></span></a></li>))}</ul>
          </section>)}

        {named && PV_ONLINE(top) && <Online id={top} />}
        {!ok && <CallCard />}
      </div>
    </article>
  )
}

const FACE = { critical: TriangleAlert, moderate: Clock, mild: Eye, healthy: CircleCheck }
/** The answer, readable at arm's length: colour and symbol say how urgent it is before any word is read. */
export function Verdict({ id, title, status, sign }: { id: string; title: string; status?: 'sure' | 'likely'; sign?: string }) {
  const L = useT()
  const d = CONDITIONS[id], Face = FACE[d.severity]
  return (
    <div className={`verdict-card ${d.severity} r`} style={nth(2)}>
      <p className="how r" style={nth(4)}><Face aria-hidden />{L.t(d.severity)}</p>
      <h1><Words text={title} wait={420} /></h1>
      {sign && <p className="sign"><span className="sr">{L.t('lookFor')}: </span><Words text={sign} wait={620} step={90} /></p>}
      <div className="r" style={nth(6)}>{(status || d.kind !== 'healthy') && <ul>
          {status && <li><i className={`bars ${status}`} aria-hidden><i /><i /><i /></i>{L.t(status)}</li>}
          {d.kind !== 'healthy' && <li>{L.t(d.kind)}</li>}</ul>}</div>
    </div>
  )
}

export function Steps({ title, ids, done, toggle }: { title?: string; ids: ActionId[]; done?: string[]; toggle?: (a: string) => void }) {
  const L = useT()
  return (
    <section className="steps">{title && <h2>{title}</h2>}
      <ul>{ids.map((a, k) => <li key={a} className="r" style={nth(k * 1.3 + 4)}>{toggle
        ? <label><input type="checkbox" checked={done!.includes(a)} onChange={() => toggle(a)} /><i><Tick aria-hidden /></i><span><u>{L.act(a)}</u></span></label>
        : <p>{L.act(a)}</p>}</li>)}</ul>
    </section>
  )
}

export function Tools({ L, top, photo }: { L: T; top: string; photo?: string }) {
  const [on, setOn] = useState(false)
  const [mute, setMute] = useState(false)
  const d = CONDITIONS[top]
  const steps = d.now.map((a) => L.act(a))
  const read = async () => {
    if (on) { hush(); return setOn(false) }
    setOn(true)
    setMute(!(await speak([L.full(top), L.t(d.severity as Severity), L.pick(d.sign), L.t('doNow'), ...steps].join('. '), L.bcp)))
    setOn(false)
  }
  return <>
    <div className="tools">
      <button className="alt" onClick={read}>{on ? <Square aria-hidden /> : <Volume2 aria-hidden />}{L.t(on ? 'stop' : 'listen')}</button>
      {photo && <button className="alt" onClick={() => share(L.full(top), steps.join('\n'), photo)}><Share2 aria-hidden />{L.t('share')}</button>}
    </div>
    {mute && <p className="note" role="status">{L.t('noVoice')}</p>}
  </>
}

export function CallCard() {
  const L = useT()
  return <a className="call" href="tel:18001801551"><Phone aria-hidden /><span><b>{L.t('callTitle')}</b><strong>1800-180-1551</strong><small>{L.t('callText')}</small></span></a>
}

function Online({ id }: { id: string }) {
  const L = useT()
  const [can, setCan] = useState(false)
  const [state, set] = useState<'idle' | 'busy' | 'fail' | Advice>('idle')
  useEffect(() => { let live = true; adviceAvailable().then((v) => live && setCan(v)); return () => { live = false } }, [])
  if (!can) return null
  return (
    <section className="online"><h2>{L.t('more')}</h2>
      {typeof state === 'object' ? <>
        <p className="long">{state.treatment}</p>
        {state.sources.length > 0 && <ul>{[...new Set(state.sources.map((s) => `${s.organization ? `${s.organization}: ` : ''}${s.source.replace(/^\d+_|\.pdf$/g, '').replaceAll('_', ' ')}, ${L.t('page')} ${s.page + 1}`))].map((s) => <li key={s}>{s}</li>)}</ul>}
      </> : <>
        <p>{L.t(state === 'fail' ? 'adviceFail' : 'moreHint')}</p>
        <button className="alt" disabled={state === 'busy'} onClick={() => { set('busy'); getAdvice(id, L.lang).then(set, () => set('fail')) }}>
          <ExternalLink aria-hidden />{L.t(state === 'busy' ? 'loading' : 'getAdvice')}</button>
      </>}
    </section>
  )
}

/** The spot that counted most, on the leaf itself. */
function Pin({ cam }: { cam: number[] }) {
  const n = Math.round(Math.sqrt(cam.length)), i = cam.indexOf(Math.max(...cam))
  return n ? <i className="pin" aria-hidden style={{ left: `${(i % n + .5) / n * 100}%`, top: `${(Math.floor(i / n) + .5) / n * 100}%` }} /> : null
}

/** Class activation map, drawn by the browser's own image smoothing. */
function Heat({ cam }: { cam: number[] }) {
  const n = Math.round(Math.sqrt(cam.length))
  const draw = (c: HTMLCanvasElement | null) => {
    const x = c?.getContext('2d')
    if (!x) return
    const im = x.createImageData(n, n)
    cam.forEach((v, i) => im.data.set([255, 200 - 140 * v, 30, 205 * v], i * 4))
    x.putImageData(im, 0, 0)
  }
  return <canvas className="heat" ref={draw} width={n} height={n} aria-hidden />
}
