import { useEffect, useState } from 'react'
import { AlarmClock, ChevronRight } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { allChecks, saveCheck, type Check } from '../lib/store'
import { replaced } from '../lib/replaced'
import { nth } from '../motion'
import { CallCard, Plant } from '../ui'
import { named } from './History'
import { daysLeft } from './Plant'
import { Steps } from './Result'
import { CropChips, DAY } from './Scan'

const day = (ms: number) => new Date(ms).toDateString()

/** What to do today for the plants found sick: the same steps as in the answer, in one place. */
export function Plan() {
  const L = useT()
  const [list, setList] = useState<Check[] | null>(null)
  const [id, setId] = useState<string | null>(null), [crop, setCrop] = useState('')
  useEffect(() => { allChecks().then(setList, () => setList([])) }, [])
  if (!list) return null
  const past = replaced(list), every = list.filter((c) => !past.has(c.id) && named(c) && CONDITIONS[c.ranked[0].id].severity !== 'healthy'), crops = [...new Set(every.map((c) => c.crop))]
  const sick = every.filter((c) => !crop || c.crop === crop).slice(0, 12), c = sick.find((x) => x.id === id) ?? sick[0]
  if (!c) return (
    <section className="plan"><header className="head full"><h1>{L.t('doNow')}</h1></header>
      <div className="empty full"><Plant crop="Cotton" /><p>{L.t('emptyPlan')}</p><a className="go" href="#/check">{L.t('scan')}</a></div>
      <div className="full"><CallCard /></div></section>
  )
  const top = c.ranked[0].id, d = CONDITIONS[top], n = d.now.filter((a) => c.done.includes(a)).length, next = c.at + 3 * DAY
  const toggle = (a: string) => {
    const x = { ...c, done: c.done.includes(a) ? c.done.filter((y) => y !== a) : [...c.done, a] }
    setList(list.map((y) => y.id === x.id ? x : y)); saveCheck(x).catch(() => undefined)
  }
  return (
    <section className="plan">
      <header className="head full"><h1>{L.t('doNow')}</h1></header>
      <div className="stack">
        {crops.length > 1 && <CropChips value={crop} set={(x) => { setCrop(x); setId(null) }} of={crops} all />}
        {sick.length > 1 && <div className="strip">{sick.map((x) => <button key={x.id} aria-pressed={x.id === c.id} aria-label={`${L.crop(x.crop)}: ${L.name(x.ranked[0].id)}, ${L.date(x.at)}`} onClick={() => setId(x.id)}><img src={x.photo} alt="" width="72" height="72" /></button>)}</div>}
        <div className="card sum r" key={c.id}>
          <div className="duo"><img src={c.photo} alt="" width="72" height="72" /><div><h2>{L.name(top)}</h2><small>{L.crop(c.crop)}, {L.date(c.at)}{c.label ? `, ${c.label}` : ''}</small></div></div>
          <span className={`flag ${d.severity}`}>{L.t(d.severity)}</span>
          <p className="prog"><b aria-label={`${n} / ${d.now.length}`}>{n} / {d.now.length}</b><progress max={d.now.length} value={n} aria-hidden /></p>
          <a className="text" href={`#/result/${c.id}`}>{L.t('openResult')}</a></div>
        <a className={`row r${daysLeft(c) ? '' : ' due'}`} style={nth(2)} href={`#/plant/${c.id}`}><AlarmClock aria-hidden /><span><b>{L.t(daysLeft(c) ? 'nextCheck' : 'again')}</b><small>{L.date(next)}</small></span><ChevronRight aria-hidden /></a>
        <ol className="week card" aria-label={L.t('nextCheck')}>{Array.from({ length: 7 }, (_, k) => { const t = Date.now() + (k - 3) * DAY, x = new Date(t)
          return <li key={k} aria-current={k === 3 ? 'date' : undefined} className={day(t) === day(next) ? 'next' : list.some((y) => day(y.at) === day(t)) ? 'did' : undefined}>
            {x.toLocaleDateString(L.bcp, { weekday: 'narrow' })}<b>{x.getDate()}</b><i aria-hidden /></li> })}</ol>
      </div>
      <div className="stack"><Steps key={c.id} ids={d.now} done={c.done} toggle={toggle} /><p className="note">{L.t('tickNote')}</p></div>
    </section>
  )
}
