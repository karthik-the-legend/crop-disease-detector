import { useEffect, useRef, useState } from 'react'
import { ChevronRight, Gauge, Trash2 } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { meta, type Meta } from '../lib/engine'
import { allChecks, removeCheck, restoreCheck, type Check } from '../lib/store'
import { dropShared } from '../lib/platform'
import { nth } from '../motion'
import { Confirm, Plant, Seek, Seg } from '../ui'
import { CropChips, DAY } from './Scan'

export const named = (c: Check) => c.status === 'sure' || c.status === 'likely'
const fine = (c: Check) => CONDITIONS[c.ranked[0].id].severity === 'healthy'
type Kind = 'well' | 'bad' | 'un'
const kindOf = (c: Check): Kind => !named(c) ? 'un' : fine(c) ? 'well' : 'bad'

export function CheckRow({ c }: { c: Check }) {
  const L = useT(), d = CONDITIONS[c.ranked[0].id]
  return <a href={`#/result/${c.id}`}><img src={c.photo} alt="" width="84" height="84" />
    <span><b>{named(c) ? L.name(c.ranked[0].id) : L.t('notSure')}</b><small>{L.crop(c.crop)}, {L.date(c.at)}{c.label ? `, ${c.label}` : ''}</small>
      {named(c) && !fine(c) && <em className={`flag ${d.severity}`}>{L.t(d.severity)}</em>}</span></a>
}

export function History() {
  const L = useT()
  const [list, setList] = useState<Check[] | null>(null), [gone, setGone] = useState<{ c: Check; after: Check[] } | null>(null), [ask, setAsk] = useState<Check | null>(null)
  const [days, setDays] = useState<'7' | '30' | '90' | 'all'>('30'), [crop, setCrop] = useState(''), [kind, setKind] = useState<Kind | 'all'>('all'), [find, setFind] = useState('')
  const timer = useRef(0)
  const load = () => allChecks().then(setList, () => setList([]))
  useEffect(() => { load(); return () => clearTimeout(timer.current) }, [])
  const drop = async (c: Check) => {
    const after = await removeCheck(c); dropShared(); await load(); setGone({ c, after })
    clearTimeout(timer.current); timer.current = window.setTimeout(() => setGone(null), 7000)
  }
  if (!list) return null
  const toast = gone && <div className="toast" role="status">{L.t('deleted')}<button onClick={async () => { await restoreCheck(gone.c, gone.after); setGone(null); load() }}>{L.t('undo')}</button></div>
  const head = <header className="head full"><h1>{L.t('history')}</h1><p>{L.t('noChecksText')}</p></header>
  if (!list.length) return <section className="history">{head}<div className="empty full"><Plant crop="Tomato" /><h2>{L.t('emptyChecks')}</h2><a className="go" href="#/check">{L.t('scan')}</a></div><Right />{toast}</section>

  const from = days === 'all' ? 0 : new Date().setHours(24, 0, 0, 0) - +days * DAY, time = list.filter((c) => c.at >= from && (!crop || c.crop === crop)), q = find.trim().toLowerCase()
  const show = time.filter((c) => (kind === 'all' || kindOf(c) === kind) && (!q || [L.crop(c.crop), named(c) ? L.name(c.ranked[0].id) : L.t('notSure'), c.label ?? ''].some((s) => s.toLowerCase().includes(q))))
  const own = [...new Set(list.map((c) => c.crop))], count = (k: Kind) => time.filter((c) => kindOf(c) === k).length
  return (
    <section className="history">
      {head}
      <div className="full"><Seg label={L.t('byDay')} value={days} set={setDays} of={[['7', L.days(7)], ['30', L.days(30)], ['90', L.days(90)], ['all', L.t('all')]]} /></div>
      {own.length > 1 && <div className="full"><CropChips value={crop} set={setCrop} of={own} all /></div>}
      <dl className="stats r"><div><dt>{L.t('history')}</dt><dd>{time.length}</dd></div><div><dt>{L.t('healthy')}</dt><dd>{count('well')}</dd></div><div><dt>{L.t('possible')}</dt><dd>{count('bad')}</dd></div></dl>
      {time.length > 0 && <Bars key={days + crop} list={time} days={days === 'all' ? Math.max(7, Math.ceil((Date.now() - Math.min(...time.map((c) => c.at))) / DAY)) : +days} />}
      <div className="full stack">
        <Seek value={find} set={setFind} label={L.t('searchGuide')} />
        <div className="chips" role="group" aria-label={L.t('history')}>{([['all', 'all'], ['bad', 'possible'], ['well', 'healthy'], ['un', 'notSure']] as const).map(([k, t]) => <button key={k} aria-pressed={kind === k} onClick={() => setKind(k)}>{L.t(t)}</button>)}</div>
        {show.length ? <ul className="list">{show.map((c, k) => (
          <li key={c.id} className="r" style={nth(Math.min(k, 6))}><CheckRow c={c} />
            <button className="icon" aria-label={`${L.t('del')}: ${L.crop(c.crop)}, ${L.date(c.at)}`} onClick={() => setAsk(c)}><Trash2 aria-hidden /></button></li>))}</ul>
          : <p role="status">{L.t('nothing')}</p>}
      </div>
      <Right />
      {ask && <Confirm title={L.t('del')} text={`${named(ask) ? L.full(ask.ranked[0].id) : L.crop(ask.crop)}, ${L.date(ask.at)}`} yes={L.t('del')} act={() => drop(ask)} close={() => setAsk(null)} />}
      {toast}
    </section>
  )
}

/** This phone's own checks, counted. Press a bar for its exact numbers. */
function Bars({ list, days }: { list: Check[]; days: number }) {
  const L = useT(), parts = Math.min(days, days === 7 ? 7 : 6), wide = days / parts * DAY, start = new Date().setHours(24, 0, 0, 0) - days * DAY
  const box = Array.from({ length: parts }, (_, i) => {
    const in_ = list.filter((c) => Math.min(parts - 1, Math.floor((c.at - start) / wide)) === i), n = (k: Kind) => in_.filter((c) => kindOf(c) === k).length
    return { at: start + i * wide, n: in_.length, un: n('un'), bad: n('bad'), well: n('well') }
  })
  const [i, set] = useState(() => box.findLastIndex((b) => b.n)), most = Math.max(...box.map((b) => b.n)), b = box[Math.max(0, i)]
  const span = (x: { at: number }) => wide > DAY ? `${L.date(x.at)} - ${L.date(x.at + wide - DAY)}` : L.date(x.at), order = [['un', 'notSure'], ['bad', 'possible'], ['well', 'healthy']] as const
  return (
    <section className="card r"><h2>{L.t('byDay')}</h2>
      <div className="bars" role="group" aria-label={L.t('byDay')}>{box.map((x, k) => <button key={x.at} aria-pressed={k === i} aria-label={`${span(x)}: ${x.n}`} onClick={() => set(k)}>
        <span>{order.map(([o]) => x[o] > 0 && <i key={o} className={o} style={{ height: `${x[o] / most * 100}%` }} />)}</span>{new Date(x.at).toLocaleDateString(L.bcp, days === 7 ? { weekday: 'narrow' } : { day: 'numeric', month: 'numeric' })}</button>)}</div>
      <div role="status"><p className="note">{span(b)}</p><ul className="key">{[...order].reverse().map(([o, t]) => <li key={o}><i className={o} aria-hidden />{L.t(t)} <b>{b[o]}</b></li>)}</ul></div>
    </section>
  )
}

/** How often the app is right in tests: kept apart from the farmer's own numbers, with the way to the details. */
function Right() {
  const L = useT(), [m, setM] = useState<Meta | null>(null)
  useEffect(() => { meta().then(setM, () => undefined) }, [])
  if (!m) return null
  const f = Math.round(m.metrics.field * 100), s = Math.round(m.metrics.sick * 100)
  return <a className="row full right" href="#/settings"><Gauge aria-hidden /><span><b>{L.t('accuracy')}</b><small>{L.t('accField')}: {f}%, {m.metrics.fieldPhotos} {L.t('photos')}</small><small>{L.t('accSick')}: {s}%, {m.metrics.sickPhotos} {L.t('photos')}</small></span><ChevronRight aria-hidden /></a>
}
