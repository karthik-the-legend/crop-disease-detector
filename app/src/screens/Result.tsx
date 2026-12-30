import { useEffect, useState } from 'react'
import { Camera, Check as Tick, ChevronDown, ChevronRight, CircleCheck, CircleHelp, Clock, CloudSun, Columns2, ExternalLink, Eye, Info, Plus, Share2, TriangleAlert, ZoomIn } from 'lucide-react'
import { CONDITIONS, NO_HEALTHY } from '../diseases'
import type { ActionId } from '../actions'
import { useT, type T } from '../i18n'
import { nth } from '../motion'
import { adviceAvailable, getAdvice, share, type Advice } from '../lib/platform'
import { getCheck, saveCheck, type Check } from '../lib/store'
import { Bar, CallCard, Listen } from '../ui'
import { Compare, type Mode } from './Compare'
import { DAY, leavesOf } from './Scan'

export const refImg = (id: string) => `./ref/${id.replace(/[^A-Za-z_]/g, '')}.webp`
export const SPRAY = new Set<ActionId>(['fungicide', 'fungicideNow', 'copper', 'neem', 'hopper', 'magnesium'])
export const PV_ONLINE = (id: string) => !/^(Rice|Cotton)___/.test(id) && !id.endsWith('healthy')

export function Result({ id }: { id: string }) {
  const L = useT()
  const [c, setC] = useState<Check | null | undefined>(), [lost, setLost] = useState(false)
  const [old, setOld] = useState<Check | null>(null), [view, setView] = useState<Mode | null>(null)
  useEffect(() => {
    getCheck(id).catch(() => undefined).then(async (x) => {
      const last = JSON.parse(sessionStorage.getItem('last') ?? 'null') as Check | null
      const cur = x ?? (last?.id === id ? last : null)
      setLost(!x && !!cur)
      setC(cur)
      if (cur?.prev) setOld((await getCheck(cur.prev)) ?? null)
    })
  }, [id])
  if (c === undefined) return null
  if (!c) return <section><Bar title={L.t('history')} /><p>{L.t('nothing')}</p><a className="go" href="#/check">{L.t('scan')}</a></section>

  const named = c.status === 'sure' || c.status === 'likely'
  const top = c.ranked[0].id, d = CONDITIONS[top]
  const ok = named && d.severity === 'healthy'
  const leaves = leavesOf(c), weak = c.status !== 'sure'
  // The photo shown is the first leaf. Its map explains its own answer, so it is offered only when that is also the answer shown.
  const cam = named && leaves[0].ranked[0].id === top && c.cam.some((v) => v > 0) ? c.cam : undefined
  const maybe = c.ranked.slice(named ? 1 : 0, 3).filter((r) => !named || r.p > 0.08).map((r) => r.id)
  const others = c.status === 'unsure' || (named && !ok) ? maybe : [], ids = named ? [top, ...others] : others
  const steps = named ? ok ? d.later.length ? d.later : d.now : d.now : []
  const said = named ? [L.t(ok ? 'healthy' : 'possible'), L.full(top), !ok && L.t(d.severity), L.t(c.status as 'sure' | 'likely'), L.t('notSureAlone'), c.soft && L.t('softNote'), NO_HEALTHY.has(c.crop) && L.t('noHealthyNote', c.crop), L.t(ok ? 'guide' : 'doNow'), ...steps.map((a) => L.act(a))]
    : [L.t('notSure'), c.status === 'unsure' ? L.t('unsureTitle') : L.t('wrongTitle', c.crop), L.t(c.status === 'unsure' ? 'unsureText' : 'wrongText'), ...others.map((i) => L.name(i))]
  const send = () => share(named ? `${L.t(ok ? 'healthy' : 'possible')}: ${L.full(top)}` : `${L.crop(c.crop)}: ${L.t('notSure')}`, [named && L.t(c.status as 'sure' | 'likely'), ...steps.map((a) => L.act(a))].filter(Boolean).join('\n'), c.photo)
  const more = leaves.length < 6 && c.status !== 'wrongCrop' && <section className="more stack">
    <p>{L.t('addLeafHint')}</p>
    <a className={weak && !named ? 'go' : 'alt'} href={`#/add/${c.id}`}><Plus aria-hidden />{L.t('addLeaf')}</a></section>
  const toggle = (a: string) => {
    const n = { ...c, done: c.done.includes(a) ? c.done.filter((x) => x !== a) : [...c.done, a] }
    setC(n); saveCheck(n).catch(() => undefined)
  }

  return (
    <article className="result">
      <Bar title={<>{L.crop(c.crop)} <small>{L.date(c.at)}</small></>}><button className="icon end" onClick={send} aria-label={L.t('share')}><Share2 aria-hidden /></button></Bar>
      <div className={`look${named ? ' two' : ''}`}>
        <Shot src={c.photo} name={L.t('yourLeaf')} open={() => setView('leaf')} />
        {named && <Shot src={refImg(top)} name={L.t('example')} open={() => setView('example')} />}
      </div>
      {view && <Compare photo={c.photo} ids={ids} cam={cam} start={view} close={() => setView(null)} />}
      <div className="say">
        {named ? <Verdict id={top} title={L.name(top)} status={c.status as 'sure' | 'likely'} />
          : <div className="verdict r"><p className="urgent moderate"><CircleHelp aria-hidden />{L.t('notSure')}</p><h1>{c.status === 'unsure' ? L.t('unsureTitle') : L.t('wrongTitle', c.crop)}</h1>
            <p>{L.t(c.status === 'unsure' ? 'unsureText' : 'wrongText')}</p></div>}
        <div className="tools"><Listen text={() => said.filter(Boolean).join('. ')} />
          {ids.length > 0 && <button className="alt" onClick={() => setView('both')}><Columns2 aria-hidden />{L.t('compare')}</button>}</div>
        {lost && <p className="alert" role="alert">{L.t('notSaved')}</p>}
        {c.soft && <p className="alert">{L.t('softNote')}</p>}
        {named && NO_HEALTHY.has(c.crop) && <p className="alert">{L.t('noHealthyNote', c.crop)}</p>}
        {named && <Steps title={L.t(ok ? 'guide' : 'doNow')} ids={steps} done={c.done} toggle={toggle} />}
        {named && !ok && d.now.some((a) => SPRAY.has(a)) && <a className="row" href="#/weather"><CloudSun aria-hidden /><span><b>{L.t('spray')}</b><small>{L.t('sprayHint')}</small></span><ChevronRight aria-hidden /></a>}
        {others.length > 0 && <section className="others stack"><h2>{L.t('other')}</h2>
          <ul className="list">{others.map((i) => (
            <li key={i}><a href={`#/guide/${encodeURIComponent(i)}`}><img src={refImg(i)} alt="" width="84" height="84" />
              <span><b>{L.name(i)}</b><small>{L.pick(CONDITIONS[i].sign)}</small></span></a></li>))}</ul></section>}
        {!named && <a className="go" href={c.status === 'wrongCrop' ? '#/check' : `#/scan/${c.id}`}><Camera aria-hidden />{L.t('retake')}</a>}
        {!ok && <CallCard />}
        {named && <a className="row" href={`#/scan/${c.id}`}><Camera aria-hidden /><span><b>{L.t('follow')}</b>{!ok && <small>{L.t('nextCheck')}: {L.date(c.at + 3 * DAY)}</small>}</span><ChevronRight aria-hidden /></a>}
        {named && <section className="why card stack"><p><b>{L.t('lookFor')}: </b>{L.pick(d.sign)}</p><p className="note">{L.t('oneLeaf')}</p>
          {cam && <button className="alt" onClick={() => setView('heat')}><Eye aria-hidden />{L.t('focus')}</button>}</section>}
        {leaves.length > 1 && <section className="leaves stack"><h3>{L.t('leavesUsed')}: {leaves.length}</h3>
          <div className="strip">{leaves.map((l, i) => <img key={i} src={l.photo} alt="" width="72" height="72" />)}</div></section>}
        {more}
        {old && <section className="then stack"><h2>{L.t('before')}</h2><ul className="list"><li>
          <a href={`#/result/${old.id}`}><img src={old.photo} alt="" width="84" height="84" />
            <span><b>{old.status === 'sure' || old.status === 'likely' ? L.name(old.ranked[0].id) : L.t('notSure')}</b><small>{L.date(old.at)}</small></span></a></li></ul></section>}
        <div>
          {named && !ok && d.later.length > 0 && <details className="fold"><summary>{L.t('doLater')}<ChevronDown aria-hidden /></summary><Steps ids={d.later} done={c.done} toggle={toggle} /></details>}
          {named && !ok && <a className="row" href={`#/guide/${encodeURIComponent(top)}`}><Info aria-hidden /><span><b>{L.t('guide')}</b><small>{L.name(top)}</small></span><ChevronRight aria-hidden /></a>}
        </div>
        {named && PV_ONLINE(top) && <Online id={top} />}
      </div>
    </article>
  )
}

/** A photo that opens large when touched. */
function Shot({ src, name, open }: { src: string; name: string; open: () => void }) {
  const L = useT()
  return <button className="pic" aria-label={`${L.t('enlarge')}: ${name}`} onClick={open}><img src={src} alt="" /><span className="tagged">{name}</span><ZoomIn className="mag" aria-hidden /></button>
}

const FACE = { critical: TriangleAlert, moderate: Clock, mild: Eye, healthy: CircleCheck }
/** The answer, readable at arm's length: colour, symbol and words all say how urgent it is. `status` is missing on guide pages. */
export function Verdict({ id, title, status, sign }: { id: string; title: string; status?: 'sure' | 'likely'; sign?: string }) {
  const L = useT(), d = CONDITIONS[id], Face = FACE[d.severity], ok = d.severity === 'healthy'
  return (
    <div className={`verdict ${d.severity} r`} style={nth(1)}>
      {status && !ok && <p className="over">{L.t('possible')}</p>}
      <h1>{ok ? L.t('healthy') : title}</h1>
      {!ok && <p className={`urgent ${d.severity}`}><Face aria-hidden />{L.t(d.severity)}</p>}
      {status && <p className="match"><i className={status} aria-hidden><i className="on" /><i className="on" /><i className={status === 'sure' ? 'on' : ''} /></i><span>{L.t(status)}{status === 'sure' && <small>{L.t('notSureAlone')}</small>}</span></p>}
      {sign && <p><b>{L.t('lookFor')}: </b>{sign}</p>}
      {d.kind !== 'healthy' && !status && <p className="flag">{L.t(d.kind)}</p>}
    </div>
  )
}

export function Steps({ title, ids, done, toggle }: { title?: string; ids: ActionId[]; done?: string[]; toggle?: (a: string) => void }) {
  const L = useT()
  return (
    <section className="steps">{title && <h2>{title}</h2>}
      <ol>{ids.map((a, k) => <li key={a}>{toggle
        ? <label><input type="checkbox" checked={done!.includes(a)} onChange={() => toggle(a)} /><em aria-hidden>{k + 1}</em><span>{L.act(a)}</span><i aria-hidden><Tick /></i></label>
        : <p><em aria-hidden>{k + 1}</em>{L.act(a)}</p>}</li>)}</ol>
    </section>
  )
}

export function Tools({ L, top }: { L: T; top: string }) {
  const d = CONDITIONS[top]
  return <div className="tools"><Listen text={() => [L.full(top), L.t(d.severity), L.pick(d.sign), L.t('doNow'), ...d.now.map((a) => L.act(a))].join('. ')} /></div>
}

function Online({ id }: { id: string }) {
  const L = useT()
  const [can, setCan] = useState(false)
  const [state, set] = useState<'idle' | 'busy' | 'fail' | Advice>('idle')
  useEffect(() => { let live = true; adviceAvailable().then((v) => live && setCan(v)); return () => { live = false } }, [])
  if (!can) return null
  return (
    <section className="online card stack"><h2>{L.t('more')}</h2>
      {typeof state === 'object' ? <>
        <p className="long">{state.treatment}</p>
        {state.sources.length > 0 && <ul className="src note">{[...new Set(state.sources.map((s) => `${s.organization ? `${s.organization}: ` : ''}${s.source.replace(/^\d+_|\.pdf$/g, '').replaceAll('_', ' ')}, ${L.t('page')} ${s.page + 1}`))].map((s) => <li key={s}>{s}</li>)}</ul>}
      </> : <>
        <p>{L.t(state === 'fail' ? 'adviceFail' : 'moreHint')}</p>
        <button className="alt" disabled={state === 'busy'} onClick={() => { set('busy'); getAdvice(id, L.lang).then(set, () => set('fail')) }}>
          <ExternalLink aria-hidden />{L.t(state === 'busy' ? 'loading' : 'getAdvice')}</button>
      </>}
    </section>
  )
}
