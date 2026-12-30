import { useEffect, useState } from 'react'
import { AlarmClock, Camera, ChevronRight, CloudRain, CloudSun, Thermometer, Wind } from 'lucide-react'
import { go } from '../App'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { chain } from '../lib/chain'
import { allChecks, saveCheck, type Check } from '../lib/store'
import { forecast, savedPlace, type Now } from '../lib/weather'
import { Bar } from '../ui'
import { CheckRow, named } from './History'
import { SPRAY } from './Result'
import { DAY } from './Scan'

/** Days until the advice says to look at the plant again (2 to 3 days after a check). */
export const daysLeft = (c: Check) => Math.max(0, Math.ceil((c.at + 3 * DAY - Date.now()) / DAY))

/** One plant: the farmer's own photos over time, when to look again, and the weather around it. */
export function Plant({ id }: { id: string }) {
  const L = useT()
  const [all, setAll] = useState<Check[] | null>(null)
  const [at, setAt] = useState<(Now & { got: number }) | null>(null)
  useEffect(() => { allChecks().then((x) => x.some((c) => c.id === id) ? setAll(x) : go('plan', true), () => go('plan', true)) }, [id])
  useEffect(() => { const p = savedPlace(); if (p) forecast(p).then((d) => setAt({ ...d.at, got: d.got }), () => undefined) }, [])
  if (!all) return null
  const same = chain(all, id), c = same[0], first = same.at(-1)!, top = c.ranked[0].id, d = CONDITIONS[top], late = daysLeft(c) === 0, sick = named(c) && d.severity !== 'healthy'
  const label = same.find((x) => x.label)?.label ?? ''
  const rename = (v: string) => { const next = { ...c, label: v.slice(0, 40) || undefined }; setAll(all.map((x) => x.id === c.id ? next : x.id !== c.id && same.includes(x) ? { ...x, label: undefined } : x)); saveCheck(next).catch(() => undefined) }
  return (
    <section className="field">
      <div className="full"><Bar title={label || L.crop(c.crop)} /></div>
      <div className="stack">
        <div className="card duo"><img src={c.photo} alt={L.t('yourLeaf')} width="112" height="112" /><div><h2>{named(c) ? L.name(top) : L.t('notSure')}</h2><p>{L.crop(c.crop)}, {L.date(c.at)}</p><a className="text" href={`#/result/${c.id}`}>{L.t('openResult')}</a></div></div>
        <div className={`row${late ? ' due' : ''}`}><AlarmClock aria-hidden /><span><b>{late ? L.t('again') : `${L.t('nextCheck')}: ${L.days(daysLeft(c))}`}</b><small>{L.date(c.at + 3 * DAY)}</small></span></div>
        <a className="go" href={`#/scan/${c.id}`}><Camera aria-hidden />{L.t('follow')}</a>
        {sick && d.now.includes('scout') && <p className="note">{L.act('scout')}</p>}
        <label className="field-name"><span>{L.t('plantName')}</span><input type="text" value={label} maxLength={40} onChange={(e) => rename(e.target.value)} /></label>
        {at && <dl className="vals"><div><CloudRain aria-hidden /><dt>{L.t('rainChance')}</dt><dd>{at.rain}%</dd></div><div><Wind aria-hidden /><dt>{L.t('windNow')}</dt><dd>{at.wind} km/h</dd></div><div><Thermometer aria-hidden /><dt>{L.t('temp')}</dt><dd>{at.heat} °C</dd></div></dl>}
        {at && <p className="note">{savedPlace()?.name || L.t('weather')}. {L.t('updated')}: {new Date(at.got).toLocaleString(L.bcp, { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' })}</p>}
        {sick && d.now.some((a) => SPRAY.has(a)) && <a className="row" href="#/weather"><CloudSun aria-hidden /><span><b>{L.t('spray')}</b></span><ChevronRight aria-hidden /></a>}
      </div>
      <div className="stack">
        <h2>{L.t('timeline')}</h2>
        {same.length > 1 && <><div className="two">{[first, c].map((x) => <figure key={x.id} className="pic"><img src={x.photo} alt={L.t('yourLeaf')} /><figcaption className="tagged">{L.date(x.at)}</figcaption></figure>)}</div><p className="note">{L.t('timelineNote')}</p></>}
        <ol className="line">{same.map((x) => <li key={x.id}><CheckRow c={{ ...x, label: undefined }} /></li>)}</ol>
      </div>
    </section>
  )
}
