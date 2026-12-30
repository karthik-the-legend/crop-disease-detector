import { useEffect, useRef, useState } from 'react'
import { CircleCheck, CloudRain, Droplets, LocateFixed, MapPin, RefreshCw, Search, Sun, Thermometer, Wind } from 'lucide-react'
import { useT } from '../i18n'
import type { Key } from '../strings'
import { findTowns, forecast, locate, savedForecast, savedPlace, type Forecast, type Place, type Why } from '../lib/weather'
import { Seg } from '../ui'

const ICON = { good: CircleCheck, rain: CloudRain, wind: Wind, hot: Sun }

export function Weather() {
  const L = useT()
  const [place, setPlace] = useState<Place | null>(savedPlace), [edit, setEdit] = useState(!place)
  const [data, setData] = useState<Forecast | null>(null), [old, setOld] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Key | null>(null)
  const [town, setTown] = useState(''), [found, setFound] = useState<Place[]>([]), turn = useRef(0), [i, setI] = useState(0), [day, setDay] = useState<'0' | '1'>('0')

  async function load(p: Place) {
    const me = ++turn.current, late = () => me !== turn.current       // a slow answer for the last place must not land under the new one
    setBusy(true); setError(null); setData(null); setOld(false)
    try { const f = await forecast(p); if (late()) return; setData(f); setI(0); setDay(f.list[0]?.day ? '1' : '0') } catch { if (late()) return; const f = savedForecast(p); if (f) { setData(f); setOld(true) }; setError('noWeather') } finally { if (!late()) setBusy(false) }
  }
  useEffect(() => { if (place) load(place); return () => { turn.current++ } }, [place])
  // Left open for a while, the page asks again: "good now" must be about now.
  useEffect(() => {
    if (!place || !data || old) return
    const stale = () => { if (!document.hidden && Date.now() - data.got > 30 * 60_000) load(place) }, id = setInterval(stale, 60_000)
    document.addEventListener('visibilitychange', stale); return () => { clearInterval(id); document.removeEventListener('visibilitychange', stale) }
  }, [place, data, old])
  const use = (p: Place) => {
    const near = { ...p, lat: +p.lat.toFixed(1), lon: +p.lon.toFixed(1) }     // nothing finer is ever kept or sent
    localStorage.setItem('place', JSON.stringify(near)); setPlace(near); setEdit(false); setFound([])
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
      const all = await findTowns(town.trim(), L.lang)
      if (all.length === 1) return use(all[0])
      setFound(all); setBusy(false); if (!all.length) setError('noTown')
    } catch { setError('noWeather'); setBusy(false) }
  }

  const next = data?.spans.find((s) => s.why === 'good')
  const now = !!next && next.day === 0 && next.from === data!.now
  const range = (s: { from: number; to: number }) => `${L.clock(s.from)} - ${L.clock(s.to)}`
  const list = data?.list ?? [], h = list[Math.min(i, list.length - 1)], part = list.filter((x) => String(x.day) === day)
  const first = data?.spans[0], why = !data || old ? '' : first && first.day === 0 && first.from === data.now ? first.why : ''
  return (
    <section className="weather">
      <header className="head full"><h1>{L.t('spray')}</h1><p>{L.t('sprayHint')}</p></header>
      {error && <p className="alert full" role="alert">{L.t(error)}{data && <small>{L.t('oldWeather')}</small>}</p>}
      <div role="status" className={busy ? 'full' : 'sr'}>{busy && <p>{L.t('loading')}<progress aria-label={L.t('loading')} /></p>}</div>
      {data && <div className="stack">
        <div className={`sky ${why}`}><Air why={why} />
          <div className="title"><span className="facts"><MapPin aria-hidden /><b>{place!.name || L.t('useLocation')}</b></span></div>
          <div className="now"><span className="deg">{data.at.heat}°C</span>{why && <span className="why">{L.t(why)}</span>}</div>
          <small>{L.t('updated')}: {new Date(data.got).toLocaleString(L.bcp, { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' })}</small></div>
        {!old && <div className={`advice ${now ? 'yes' : 'no'}`}><b>{L.t(now ? 'sprayYes' : next ? 'sprayWait' : 'sprayNone')}</b>{next && <span>{L.t(next.day ? 'tomorrow' : 'today')}, {range(next)}</span>}</div>}
        <dl className="vals"><div><Thermometer aria-hidden /><dt>{L.t('temp')}</dt><dd>{data.at.heat} °C</dd></div><div><CloudRain aria-hidden /><dt>{L.t('rainChance')}</dt><dd>{data.at.rain}%</dd></div>
          <div><Wind aria-hidden /><dt>{L.t('windNow')}</dt><dd>{data.at.wind} km/h</dd></div>{data.at.humid != null && <div><Droplets aria-hidden /><dt>{L.t('humid')}</dt><dd>{data.at.humid}%</dd></div>}</dl>
      </div>}
      {data && list.length > 0 && <div className="stack hours">
        {list.some((x) => x.day === 1) && list.some((x) => x.day === 0) && <Seg label={L.t('slide')} value={day} set={(d) => { setDay(d); setI(list.findIndex((x) => String(x.day) === d)) }} of={[['0', L.t('today')], ['1', L.t('tomorrow')]]} />}
        <div className="hoursrow" role="group" aria-label={L.t('slide')}>{part.map((x) => { const I = old ? CloudRain : ICON[x.why as Why], k = list.indexOf(x)
          return <button key={x.hour} className={old ? '' : x.why} aria-pressed={k === i} onClick={() => setI(k)}><span>{L.clock(x.hour)}</span><I aria-hidden />{x.heat != null && <b>{x.heat}°</b>}<span>{x.rain ?? 0}%</span></button> })}</div>
        <p className="card" role="status"><b>{L.t(h.day ? 'tomorrow' : 'today')}, {L.clock(h.hour)}</b>{!old && <>: {L.t(h.why)}</>}<br />{L.t('rainChance')} {h.rain ?? 0}%, {L.t('windNow')} {h.wind} km/h{h.heat != null && <>, {h.heat} °C</>}</p>
        {!old && <><ul className="spans card">{data.spans.filter((s) => String(s.day) === day).map((s) => { const I = ICON[s.why as Why]; return <li key={s.from} className={s.why}><I aria-hidden /><b>{L.t(s.why)}</b><span>{range(s)}</span></li> })}</ul>
          <p className="alert">{L.t('sprayNote')}</p><p className="note">{L.t('sprayRule')}</p></>}
      </div>}
      <div className="where full">
        {place && !edit ? <div className="acts"><button className="alt" disabled={busy} onClick={() => load(place)}><RefreshCw aria-hidden />{L.t('refresh')}</button><button className="alt" onClick={() => setEdit(true)}><MapPin aria-hidden />{L.t('otherPlace')}</button></div>
          : <><button className={place ? 'alt' : 'go'} disabled={busy} onClick={here}><LocateFixed aria-hidden />{L.t('useLocation')}</button>
            <form onSubmit={search}><label htmlFor="town">{L.t('town')}</label>
              <div><input type="text" id="town" value={town} onChange={(e) => setTown(e.target.value)} autoComplete="address-level2" enterKeyHint="search" />
                <button className="alt" disabled={busy}><Search aria-hidden />{L.t('find')}</button></div></form>
            {found.length > 0 && <div className="acts found" role="group" aria-label={L.t('otherPlace')}>{found.map((p) => <button key={p.name} className="alt" onClick={() => use(p)}><MapPin aria-hidden />{p.name}</button>)}</div>}</>}
        <p className="note">{L.t('placePriv')}</p>
        <a className="note text" href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo.com, CC BY 4.0</a>
      </div>
    </section>
  )
}

/** A little weather behind the numbers. */
function Air({ why }: { why: string }) {
  return <svg className="air" viewBox="0 0 400 200" preserveAspectRatio="xMaxYMin slice" aria-hidden fill="none" stroke="#fff" strokeLinecap="round" strokeWidth="3">
    {why === 'rain' ? Array.from({ length: 9 }, (_, k) => <path key={k} className="d" style={{ animationDelay: `${-k * .23}s` }} d={`M${215 + k * 21} ${40 + k * 37 % 90}l-6 18`} />)
      : why === 'wind' ? [50, 82, 114].map((y, k) => <path key={y} className="w" style={{ animationDelay: `${-k * .7}s` }} d={`M${210 + k * 14} ${y}h${110 - k * 14}q22 0 22 -14t-16 -10`} />)
      : <g className="s" stroke="#ffe9a8"><circle cx="330" cy="40" r="26" fill="#ffe9a8" />{Array.from({ length: 8 }, (_, k) => <path key={k} transform={`rotate(${k * 45} 330 40)`} d="M330 2v-10" />)}</g>}
    <path className="c" stroke="none" fill="#fff" opacity=".35" d="M250 118a20 20 0 0 1 36-14 28 28 0 0 1 52 6 18 18 0 0 1 4 36h-86a15 15 0 0 1-6-28z" /></svg>
}
