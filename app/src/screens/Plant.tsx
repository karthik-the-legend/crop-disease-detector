import { useEffect, useState } from 'react'
import { AlarmClock, ArrowLeft, Camera, Droplet, Leaf, Sun, Wind } from 'lucide-react'
import { go } from '../App'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { getCheck, type Check } from '../lib/store'
import { forecast, savedPlace, type Now } from '../lib/weather'
import { nth, Stage, still, Words } from '../motion'
import { SPRAY } from './Result'
import { DAY } from './Scan'

/** Days until the advice says to look at the plant again (2 to 3 days after a check). */
export const daysLeft = (c: Check) => Math.max(0, Math.ceil((c.at + 3 * DAY - Date.now()) / DAY))

/** One sick plant: when to look at it again, and the weather around it. */
export function Plant({ id }: { id: string }) {
  const L = useT()
  const [c, setC] = useState<Check | null>(null)
  const [on, setOn] = useState(false)
  const [at, setAt] = useState<Now | null>(null)
  useEffect(() => { getCheck(id).then((x) => x ? setC(x) : go('plan', true), () => go('plan', true)) }, [id])
  useEffect(() => { const p = savedPlace(); if (p) forecast(p).then((d) => setAt(d.at), () => undefined) }, [])
  useEffect(() => { const t = setTimeout(() => setOn(true), still() ? 0 : 850); return () => clearTimeout(t) }, [])
  if (!c) return null
  const top = c.ranked[0].id, d = CONDITIONS[top], left = daysLeft(c), late = left === 0, part = on ? Math.max(left / 3, .02) : 1
  return (
    <section className="field">
      <header className="bar"><button className="icon" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft aria-hidden /></button></header>
      <h1><Words text={L.t(late ? 'again' : 'follow')} wait={120} last /></h1>
      <div className="pot r" style={nth(3)}>
        <div className="who"><h2>{L.crop(c.crop)}</h2><p>{L.name(top)}<br />{L.date(c.at)}</p></div>
        <div className={`ring${on && late ? ' late' : ''}`}><svg viewBox="0 0 78 78" aria-hidden><circle cx="39" cy="39" r="34" /><circle cx="39" cy="39" r="34" pathLength={100} strokeDasharray={`${part * 96} 100`} /></svg><b>{L.days(left)}</b></div>
        <Stage droop={on ? late ? 1 : .35 : 0} />
        <div className="foot"><span className={`chip${on && late ? ' warn' : ''}`}>{on && late ? <AlarmClock aria-hidden /> : <Leaf aria-hidden />}{on && late ? L.t('again') : L.date(c.at + 3 * DAY)}</span></div>
      </div>
      <a className="go r" style={nth(5)} href={`#/scan/${c.id}`}><Camera aria-hidden />{L.t('takePhoto')}</a>
      {at && <div className="three">
        <div className="r" style={nth(0)}><Droplet aria-hidden className="blue" />{L.t('rain')}<b>{at.rain}<small>%</small></b></div>
        <div className="r" style={nth(1)}><Wind aria-hidden />{L.t('windNow')}<b>{at.wind}<small>km/h</small></b></div>
        <div className="r" style={nth(2)}><Sun aria-hidden className="gold" />{L.t('today')}<b>{at.heat}<small>°C</small></b></div></div>}
      {d.now.some((a) => SPRAY.has(a)) && <a className="alt r" style={nth(6)} href="#/weather"><Droplet aria-hidden />{L.t('spray')}</a>}
      {d.now.includes('scout') && <p className="msg r" style={nth(7)}><i><Leaf aria-hidden /></i><span><Words text={L.act('scout')} wait={900} step={95} /></span></p>}
    </section>
  )
}
