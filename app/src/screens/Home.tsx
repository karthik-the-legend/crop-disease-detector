import { useEffect, useState } from 'react'
import { AlarmClock, BookOpen, Camera, ChevronRight, CloudSun, Images, LayoutGrid, ListChecks, Settings as Gear } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { allChecks, type Check } from '../lib/store'
import { replaced } from '../lib/replaced'
import { savedForecast, savedPlace } from '../lib/weather'
import { nth } from '../motion'
import { CallCard, Plant } from '../ui'
import { CheckRow, named } from './History'
import { due, savedCrop } from './Scan'
import { Shots } from './Tips'

/** Check a leaf, what is waiting, and a person to call. New here: how to take the photo. Been here: your own plants. */
export function Home() {
  const L = useT(), crop = savedCrop()
  const [list, setList] = useState<Check[] | null>(null)
  useEffect(() => { allChecks().then(setList, () => setList([])) }, [])
  const old = list && due(list)
  const past = replaced(list ?? []), todo = list?.find((c) => c !== old && !past.has(c.id) && named(c) && CONDITIONS[c.ranked[0].id].severity !== 'healthy' && CONDITIONS[c.ranked[0].id].now.some((a) => !c.done.includes(a)))
  const place = savedPlace(), sky = place && savedForecast(place), fresh = sky && Date.now() - sky.got < 3 * 3600_000 ? sky : null
  const left = todo && CONDITIONS[todo.ranked[0].id].now.filter((a) => !todo.done.includes(a)).length
  const tiles = [
    { to: 'guide', icon: BookOpen, text: L.t('guide') }, { to: 'weather', icon: CloudSun, text: L.t('weather') },
    { to: 'check', icon: LayoutGrid, text: L.t('many') }, { to: `explore/${crop ?? 'Cotton'}`, icon: Images, text: L.t('explore') },
  ]
  return (
    <section className="home">
      <header className="top"><img src="./icons/mark.svg" alt="" width="40" height="40" /><b>{L.t('appName')}</b>
        <a className="icon" href="#/settings" aria-label={L.t('settings')}><Gear aria-hidden /></a></header>
      <div className="hero r">
        <div className="hero-top"><div><h1>{L.t('heroTitle')}</h1><p>{L.t('heroText')}</p></div><Plant crop={crop ?? 'Cotton'} alive /></div>
        {crop && <a className="chosen" href="#/check"><span>{L.crop(crop)}</span><em>{L.t('change')}</em></a>}
        <a className="go" href={crop ? '#/check/camera' : '#/check'}>{crop ? <><Camera aria-hidden />{L.t('takePhoto')}</> : L.t('chooseCrop')}</a>
      </div>
      <div className="side stack">
        {old && <a className="row due r" href={`#/plant/${old.id}`} style={nth(1)}><AlarmClock aria-hidden /><span><b>{L.t('again')}</b><small>{L.crop(old.crop)}: {L.name(old.ranked[0].id)}</small></span><ChevronRight aria-hidden /></a>}
        {todo && <a className="row todo r" href="#/plan" style={nth(2)}><ListChecks aria-hidden /><span><b>{L.t('doNow')} ({left})</b><small>{L.crop(todo.crop)}: {L.name(todo.ranked[0].id)}</small></span><ChevronRight aria-hidden /></a>}
        {fresh && <a className="row" href="#/weather"><CloudSun aria-hidden /><span><b>{fresh.at.heat} °C, {L.t('rainChance')} {fresh.at.rain}%</b><small>{place!.name || L.t('weather')}</small></span><ChevronRight aria-hidden /></a>}
        <CallCard />
      </div>
      <nav className="tiles r" style={nth(3)} aria-label={L.t('home')}>{tiles.map(({ to, icon: I, text }) => <a key={text} href={`#/${to}`}><I aria-hidden /><span>{text}</span></a>)}</nav>
      {list && (list.length
        ? <section className="recent stack r" style={nth(4)}><div className="title"><h2>{L.t('history')}</h2><a className="text" href="#/history">{L.t('all')} ({list.length})</a></div>
          <ul className="list">{list.slice(0, 3).map((c) => <li key={c.id}><CheckRow c={c} /></li>)}</ul></section>
        : <section className="stack r" style={nth(4)}><h2>{L.t('tips')}</h2><Shots /></section>)}
    </section>
  )
}
