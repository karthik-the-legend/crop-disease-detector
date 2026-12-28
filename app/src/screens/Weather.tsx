import { useEffect, useState, type CSSProperties } from 'react'
import { CircleCheck, CloudRain, LocateFixed, Search, Sun, Wind } from 'lucide-react'
import { useT, type T } from '../i18n'
import type { Key } from '../strings'
import { findTown, forecast, locate, savedPlace, type Hour, type Place, type Why } from '../lib/weather'
import { nth, Stage, Words } from '../motion'

type Data = Awaited<ReturnType<typeof forecast>>
const ICON = { good: CircleCheck, rain: CloudRain, wind: Wind, hot: Sun }

export function Weather() {
  const L = useT()
  const [place, setPlace] = useState<Place | null>(savedPlace)
  const [data, setData] = useState<Data | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Key | null>(null)
  const [town, setTown] = useState('')
  const [i, setI] = useState(0)

  async function load(p: Place) {
    setBusy(true); setError(null); setData(null)
    try { setData(await forecast(p)); setI(0) } catch { setError('noWeather') } finally { setBusy(false) }
  }
  useEffect(() => { if (place) load(place) }, [place])
  const use = (p: Place) => {
    const near = { ...p, lat: +p.lat.toFixed(1), lon: +p.lon.toFixed(1) }     // nothing finer is ever kept or sent
    localStorage.setItem('place', JSON.stringify(near)); setPlace(near)
  }
  async function here() {
    setBusy(true); setError(null)
    try { use(await locate()) } catch { setError('noPlace'); setBusy(false) }
  }
  async function search(e: React.FormEvent) {
    e.preventDefault()
    if (!town.trim()) return
    setBusy(true); setError(null)
    try {
      const p = await findTown(town.trim(), L.lang)
      if (p) use(p); else { setError('noTown'); setBusy(false) }
    } catch { setError('noWeather'); setBusy(false) }
  }

  const next = data?.spans.find((s) => s.why === 'good')
  const now = !!next && next.day === 0 && next.from === data!.now
  const range = (s: { from: number; to: number }) => `${L.clock(s.from)} - ${L.clock(s.to)}`
  const list = data?.list ?? [], h = list[Math.min(i, list.length - 1)]
  return (
    <section className="weather">
      <div className={`sky ${h?.why ?? ''}`}><Stage sky={h?.why} /></div>
      <div className="sheetlike r" style={nth(1)}>
        <header className="head"><h1><Words text={L.t('spray')} wait={200} /></h1>{!data && <p>{L.t('sprayHint')}</p>}</header>
        {error && <p className="alert" role="alert">{L.t(error)}</p>}
        <div role="status">{busy && <p className="progress">{L.t('loading')}<progress aria-label={L.t('loading')} /></p>}
          {data && <div className={`verdict ${now ? 'yes' : 'no'}`}>
            {place!.name && <small>{place!.name}</small>}
            <b>{L.t(now ? 'sprayYes' : next ? 'sprayWait' : 'sprayNone')}</b>
            {next && <strong>{L.t(next.day ? 'tomorrow' : 'today')}, {range(next)}</strong>}
          </div>}</div>
        {h && <Hours L={L} list={list} i={Math.min(i, list.length - 1)} set={setI} />}
        {data && <><p className="note strong">{L.t('sprayNote')}</p><p className="note">{L.t('sprayRule')}</p></>}
        {data && ([0, 1] as const).map((day) => {
          const part = data.spans.filter((s) => s.day === day)
          return part.length > 0 && <section key={day}><h2>{L.t(day ? 'tomorrow' : 'today')}</h2>
            <ul className="hours">{part.map((s) => { const I = ICON[s.why as Why]; return <li key={s.from} className={s.why}><I aria-hidden /><b>{L.t(s.why)}</b><span>{range(s)}</span></li> })}</ul></section>
        })}
        <div className="where">
          <button className={place ? 'alt' : 'go'} disabled={busy} onClick={here}><LocateFixed aria-hidden />{L.t('useLocation')}</button>
          <form onSubmit={search}><label htmlFor="town">{L.t('town')}</label>
            <div><input id="town" value={town} onChange={(e) => setTown(e.target.value)} autoComplete="address-level2" enterKeyHint="search" />
              <button className="alt" disabled={busy}><Search aria-hidden />{L.t('find')}</button></div></form>
          <p className="note">{L.t('placePriv')}</p>
        </div>
        <a className="note source" href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo.com, CC BY 4.0</a>
      </div>
    </section>
  )
}

/** Slide along today and tomorrow. The plant above stands in the weather of the hour chosen. */
function Hours({ L, list, i, set }: { L: T; list: Hour[]; i: number; set: (i: number) => void }) {
  const h = list[i], I = ICON[h.why], part = list.length > 1 ? i / (list.length - 1) : 1
  const text = `${L.t(h.day ? 'tomorrow' : 'today')}, ${L.clock(h.hour)}: ${L.t(h.why)}`
  return (
    <div className="when">
      <div><p>{L.t(h.day ? 'tomorrow' : 'today')}<b>{L.clock(h.hour)}</b></p><strong key={h.why} className={h.why}>{L.t(h.why)}</strong></div>
      <div className="slide" style={{ '--p': part } as CSSProperties}>
        <div className="fill" aria-hidden>{[0, 1].map((k) => <svg key={k} viewBox="0 0 800 66" preserveAspectRatio="none"><path d={`M0 ${k ? 22 : 12} Q50 ${k ? 12 : 4} 100 ${k ? 22 : 12} T200 ${k ? 22 : 12} T300 ${k ? 22 : 12} T400 ${k ? 22 : 12} T500 ${k ? 22 : 12} T600 ${k ? 22 : 12} T700 ${k ? 22 : 12} T800 ${k ? 22 : 12} V66 H0Z`} /></svg>)}</div>
        <i aria-hidden key={h.why}><I /></i>
        <input type="range" min="0" max={list.length - 1} value={i} onChange={(e) => set(+e.target.value)} aria-label={L.t('slide')} aria-valuetext={text} />
      </div>
      <p className="note" aria-hidden>{L.t('slide')}</p>
    </div>
  )
}
