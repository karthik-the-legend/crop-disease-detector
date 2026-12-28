import { useEffect, useState } from 'react'
import { AlarmClock, ChevronRight, ListChecks } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { allChecks, saveCheck, type Check } from '../lib/store'
import { nth, Words } from '../motion'
import { daysLeft } from './Plant'
import { CallCard, Steps } from './Result'
import { DAY } from './Scan'

const day = (ms: number) => new Date(ms).toDateString()

/** What to do today for the plants found sick: the same steps as in the answer, in one place. */
export function Plan() {
  const L = useT()
  const [list, setList] = useState<Check[] | null>(null)
  const [id, setId] = useState<string | null>(null)
  useEffect(() => { allChecks().then(setList, () => setList([])) }, [])
  if (!list) return null
  const sick = list.filter((c) => (c.status === 'sure' || c.status === 'likely') && CONDITIONS[c.ranked[0].id].severity !== 'healthy').slice(0, 6)
  const c = sick.find((x) => x.id === id) ?? sick[0]
  if (!c) return (
    <section className="plan"><h1><Words text={L.t('doNow')} wait={100} /></h1>
      <div className="none r" style={nth(2)}><ListChecks aria-hidden className="dr" /><p>{L.t('noChecks')}. {L.t('noChecksText')}</p><a className="go" href="#/check">{L.t('scan')}</a></div>
      <div className="r" style={nth(3)}><CallCard /></div></section>
  )
  const top = c.ranked[0].id, d = CONDITIONS[top], n = d.now.filter((a) => c.done.includes(a)).length, next = c.at + 3 * DAY
  const toggle = (a: string) => {
    const x = { ...c, done: c.done.includes(a) ? c.done.filter((y) => y !== a) : [...c.done, a] }
    setList(list.map((y) => y.id === x.id ? x : y)); saveCheck(x).catch(() => undefined)
  }
  return (
    <section className="plan">
      <header className="title"><h1><Words text={L.t('doNow')} wait={100} /></h1><span className={`flag ${d.severity} r`} style={nth(2)}>{L.t(d.severity)}</span></header>
      <ol className="week r" style={nth(1)}>{Array.from({ length: 7 }, (_, k) => { const t = Date.now() + (k - 3) * DAY, x = new Date(t)
        return <li key={k} aria-current={k === 3 ? 'date' : undefined} className={day(t) === day(next) ? 'next' : list.some((y) => day(y.at) === day(t)) ? 'did' : undefined}>
          {x.toLocaleDateString(L.bcp, { weekday: 'narrow' })}<b>{x.getDate()}</b></li> })}</ol>
      {sick.length > 1 && <div className="strip pick r" style={nth(2)}>{sick.map((x) => <button key={x.id} aria-pressed={x.id === c.id} aria-label={`${L.crop(x.crop)}: ${L.name(x.ranked[0].id)}, ${L.date(x.at)}`} onClick={() => setId(x.id)}><img src={x.photo} alt="" width="60" height="60" /></button>)}</div>}
      <a className="sum r" style={nth(2)} href={`#/result/${c.id}`}><span>{L.crop(c.crop)}<small>{L.date(c.at)}</small></span>
        <strong>{L.name(top)}</strong><b key={n} aria-label={`${n} / ${d.now.length}`}>{n} / {d.now.length}</b><i><i style={{ width: `${n / d.now.length * 100}%` }} /></i></a>
      <Steps key={c.id} ids={d.now} done={c.done} toggle={toggle} />
      <a className="row r" style={nth(8)} href={`#/plant/${c.id}`}><AlarmClock aria-hidden /><span><b>{L.t(daysLeft(c) ? 'follow' : 'again')}</b><small>{L.date(next)}</small></span><ChevronRight aria-hidden /></a>
    </section>
  )
}
