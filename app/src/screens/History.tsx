import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { ScanLine, Trash2 } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { meta, type Meta } from '../lib/engine'
import { allChecks, removeCheck, saveCheck, type Check } from '../lib/store'
import { Count, nth, Words } from '../motion'
import { DAY } from './Scan'

const named = (c: Check) => c.status === 'sure' || c.status === 'likely'
const fine = (c: Check) => CONDITIONS[c.ranked[0].id].severity === 'healthy'

export function CheckRow({ c }: { c: Check }) {
  const L = useT(), d = CONDITIONS[c.ranked[0].id]
  return <a href={`#/result/${c.id}`}><img src={c.photo} alt="" width="72" height="72" />
    <span><b>{named(c) ? L.name(c.ranked[0].id) : L.t('notSure')}</b><small>{L.crop(c.crop)}, {L.date(c.at)}</small>
      {named(c) && <em className={`flag ${d.severity}`}>{L.t(d.severity)}</em>}</span></a>
}

export function History() {
  const L = useT()
  const [list, setList] = useState<Check[] | null>(null)
  const [gone, setGone] = useState<Check | null>(null)
  const timer = useRef(0)
  const load = () => allChecks().then(setList, () => setList([]))
  useEffect(() => { load(); return () => clearTimeout(timer.current) }, [])
  const drop = async (c: Check) => {
    await removeCheck(c.id); await load(); setGone(c)
    clearTimeout(timer.current); timer.current = window.setTimeout(() => setGone(null), 7000)
  }
  if (!list) return null
  return (
    <section className="history">
      <header className="head"><h1><Words text={L.t('history')} wait={100} /></h1><p className="r" style={nth(1)}>{L.t('noChecksText')}</p></header>
      {list.some(named) && <Charts list={list} />}
      {!list.length && <a className="go r" style={nth(2)} href="#/check">{L.t('scan')}</a>}
      <Right />
      <ul>{list.map((c, k) => (
        <li key={c.id} className="r" style={nth(Math.min(k, 6) + 8)}>
          <CheckRow c={c} />
          <button className="icon" aria-label={`${L.t('del')}: ${L.crop(c.crop)}, ${L.date(c.at)}`} onClick={() => drop(c)}><Trash2 aria-hidden /></button>
        </li>))}</ul>
      {gone && <div className="toast" role="status">{L.t('deleted')}<button onClick={async () => { await saveCheck(gone); setGone(null); load() }}>{L.t('undo')}</button></div>}
    </section>
  )
}

const SPAN = [{ days: 7, parts: 7 }, { days: 30, parts: 6 }, { days: 90, parts: 6 }]
/** This phone's own checks, drawn: the share that looked healthy, and how many leaves were checked. */
function Charts({ list }: { list: Check[] }) {
  const L = useT()
  // Open on the shortest time that has something to show.
  const [k, setK] = useState(() => Math.max(0, SPAN.findIndex((s) => list.some((c) => named(c) && Date.now() - c.at < s.days * DAY))))
  const { days, parts } = SPAN[k], wide = days / parts * DAY, end = new Date().setHours(24, 0, 0, 0), start = end - days * DAY
  const seen = list.filter((c) => c.at >= start), sure = seen.filter(named), ok = sure.filter(fine).length
  const box = Array.from({ length: parts }, (_, i) => {
    const in_ = seen.filter((c) => Math.floor((c.at - start) / wide) === i), n = in_.filter(named)
    return { at: start + i * wide, n: in_.length, share: n.length ? n.filter(fine).length / n.length * 100 : null }
  })
  const x = (i: number) => 12 + i * 296 / (parts - 1), y = (v: number) => 14 + (100 - v) * .78
  const pts = box.flatMap((b, i) => b.share === null ? [] : [{ x: x(i), y: y(b.share), v: b.share }])
  const line = pts.reduce((d, p, i) => { if (!i) return `M${p.x} ${p.y}`; const q = pts[i - 1], m = (q.x + p.x) / 2; return `${d}C${m} ${q.y} ${m} ${p.y} ${p.x} ${p.y}` }, '')
  const low = pts.length > 1 ? pts.reduce((a, b) => b.v < a.v ? b : a) : null, most = Math.max(1, ...box.map((b) => b.n))
  const pct = sure.length ? Math.round(ok / sure.length * 100) : 0
  return (
    <div className="charts">
      <div className="seg r" style={{ ...nth(1), '--k': k } as CSSProperties} role="group"><i aria-hidden />{SPAN.map((s, i) => <button key={s.days} aria-pressed={i === k} onClick={() => setK(i)}>{L.days(s.days)}</button>)}</div>
      <div className="share r" style={nth(2)}><p>{L.t('healthy')}<b><Count to={pct} /><small>%</small></b></p><span className="chip">{ok} / {sure.length}</span></div>
      {low && <div className="box r" style={nth(3)}><svg key={k} className="line" viewBox="0 0 320 112" role="img" aria-label={`${L.t('healthy')}: ${box.filter((b) => b.share !== null).map((b) => `${L.date(b.at)} ${Math.round(b.share!)}%`).join(', ')}`}>
        <path d={line} pathLength={1} />{low.v < 100 && <circle className="low" cx={low.x} cy={low.y} r="5" />}<circle cx={pts.at(-1)!.x} cy={pts.at(-1)!.y} r="5" /></svg>
        <div className="axis" aria-hidden>{box.map((b) => <span key={b.at}>{new Date(b.at).toLocaleDateString(L.bcp, days === 7 ? { weekday: 'narrow' } : { day: 'numeric', month: 'numeric' })}</span>)}</div></div>}
      <div className="box count r" style={nth(4)}><ScanLine aria-hidden /><p>{L.t('leavesUsed')}<b><Count to={seen.length} /></b></p>
        <div className="cols" key={k} aria-hidden>{box.map((b, i) => <i key={b.at} style={{ '--h': b.n / most, '--j': i } as CSSProperties} />)}</div></div>
    </div>
  )
}

/** How often the app is right, always next to its answers. */
function Right() {
  const L = useT()
  const [m, setM] = useState<Meta | null>(null)
  useEffect(() => { meta().then(setM, () => undefined) }, [])
  if (!m) return null
  const f = Math.round(m.metrics.field * 100), s = Math.round(m.metrics.sick * 100)
  return (
    <a className="box right r" style={nth(5)} href="#/settings">
      <svg viewBox="0 0 120 66" aria-hidden><path d="M10 60A50 50 0 0 1 110 60" /><path d="M10 60A50 50 0 0 1 110 60" pathLength={100} style={{ '--v': `${f} 200` } as CSSProperties} /></svg>
      <b className="pc">{f}%</b><span><b>{L.t('accuracy')}</b><small>{L.t('accField')}: {f}%, {m.metrics.fieldPhotos} {L.t('photos')}</small><small>{L.t('accSick')}: {s}%, {m.metrics.sickPhotos} {L.t('photos')}</small></span></a>
  )
}
