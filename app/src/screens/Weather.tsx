import { useEffect, useState } from 'react'
import { ArrowLeft, CircleCheck, CloudRain, LocateFixed, Search, Sun, Wind } from 'lucide-react'
import { useT, type T } from '../i18n'
import type { Key } from '../strings'
import { findTown, forecast, locate, type Place, type Why } from '../lib/weather'

type Data = Awaited<ReturnType<typeof forecast>>
const ICON = { good: CircleCheck, rain: CloudRain, wind: Wind, hot: Sun }
const clock = (h: number, L: T) => new Date(2000, 0, 1, h).toLocaleTimeString(L.bcp, { hour: 'numeric', hour12: true })

export function Weather() {
  const L = useT()
  const [place, setPlace] = useState<Place | null>(() => JSON.parse(localStorage.getItem('place') ?? 'null'))
  const [data, setData] = useState<Data | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Key | null>(null)
  const [town, setTown] = useState('')

  async function load(p: Place) {
    setBusy(true); setError(null); setData(null)
    try { setData(await forecast(p)) } catch { setError('noWeather') } finally { setBusy(false) }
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
  const range = (s: { from: number; to: number }) => `${clock(s.from, L)} - ${clock(s.to, L)}`
  return (
    <section className="weather">
      <header className="bar"><button className="icon" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft /></button><h1>{L.t('spray')}</h1></header>
      {error && <p className="alert" role="alert">{L.t(error)}</p>}
      <div role="status">{busy && <p className="progress">{L.t('loading')}<progress /></p>}
        {data && <div className={`verdict ${now ? 'yes' : 'no'}`}>
          {place!.name && <small>{place!.name}</small>}
          <b>{L.t(now ? 'sprayYes' : next ? 'sprayWait' : 'sprayNone')}</b>
          {next && <strong>{L.t(next.day ? 'tomorrow' : 'today')}, {range(next)}</strong>}
        </div>}</div>
      {data && ([0, 1] as const).map((day) => {
        const list = data.spans.filter((s) => s.day === day)
        return list.length > 0 && <section key={day}><h2>{L.t(day ? 'tomorrow' : 'today')}</h2>
          <ul className="hours">{list.map((s) => { const I = ICON[s.why as Why]; return <li key={s.from} className={s.why}><I aria-hidden /><b>{L.t(s.why)}</b><span>{range(s)}</span></li> })}</ul></section>
      })}
      {data && <><p className="note">{L.t('sprayRule')}</p><p className="note strong">{L.t('sprayNote')}</p></>}
      <div className="where">
        <button className={place ? 'alt' : 'go'} disabled={busy} onClick={here}><LocateFixed aria-hidden />{L.t('useLocation')}</button>
        <form onSubmit={search}><label htmlFor="town">{L.t('town')}</label>
          <div><input id="town" value={town} onChange={(e) => setTown(e.target.value)} autoComplete="address-level2" enterKeyHint="search" />
            <button className="alt" disabled={busy}><Search aria-hidden />{L.t('find')}</button></div></form>
        <p className="note">{L.t('placePriv')}</p>
      </div>
      <a className="note source" href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo.com, CC BY 4.0</a>
    </section>
  )
}
