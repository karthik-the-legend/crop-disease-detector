import { useEffect, useState } from 'react'
import { AlarmClock, BookOpen, Camera, ChevronRight, CloudSun, Images, Languages, Search, Settings as Gear } from 'lucide-react'
import { useT } from '../i18n'
import { allChecks, type Check } from '../lib/store'
import { nth, Stage, Words } from '../motion'
import { CheckRow } from './History'
import { CallCard } from './Result'
import { due } from './Scan'
import { Shots } from './Tips'
import { ThemeButton } from './Welcome'

/** Only what someone needs first: check a leaf, what is waiting for them, and a person to call. */
export function Home({ theme }: { theme: () => void }) {
  const L = useT()
  const [list, setList] = useState<Check[] | null>(null)
  useEffect(() => { allChecks().then(setList, () => setList([])) }, [])
  const old = list && due(list)
  const tiles = [
    { to: 'guide', icon: BookOpen, text: L.t('guide') }, { to: 'weather', icon: CloudSun, text: L.t('weather') },
    { to: 'check', icon: Images, text: L.t('many') }, { to: 'settings', icon: Languages, text: L.t('language') },
  ]
  return (
    <section className="home">
      <header className="top r"><img src="./icons/mark.svg" alt="" width="46" height="46" /><b>{L.t('appName')}</b>
        <ThemeButton flip={theme} /><a className="icon" href="#/settings" aria-label={L.t('settings')}><Gear aria-hidden /></a></header>
      {old && <a className="island" href={`#/plant/${old.id}`}><i><AlarmClock aria-hidden /></i>
        <span><b>{L.t('again')}</b><small>{L.crop(old.crop)}: {L.name(old.ranked[0].id)}</small></span><ChevronRight aria-hidden /></a>}
      <h1><Words text={L.t('homeTitle')} wait={150} last /></h1>
      <a className="find r" style={nth(4)} href="#/check"><Search aria-hidden /><span>{L.t('whichCrop')}</span><Camera aria-hidden /></a>
      <div className="start r" style={nth(5)}>
        <h2>{L.t('scan')}</h2><p>{L.t('tipGood')}</p><a className="go" href="#/check">{L.t('takePhoto')}</a>
        <div className="corners" aria-hidden><i /><i /><i /><i /></div><Stage />
      </div>
      <nav className="tiles" aria-label={L.t('home')}>{tiles.map(({ to, icon: I, text }, k) => <a key={to} className="r" style={nth(7 + k)} href={`#/${to}`}><I aria-hidden className="dr" /><span>{text}</span></a>)}</nav>
      {list && (list.length
        ? <section className="history r" style={nth(11)}><div className="title"><h2>{L.t('history')}</h2>{list.length > 2 && <a className="text" href="#/history">{L.t('all')} ({list.length})</a>}</div>
          <ul className={list.length > 1 ? 'pile' : ''}>{list.slice(0, 2).map((c) => <li key={c.id}><CheckRow c={c} /></li>)}</ul></section>
        : <section className="r" style={nth(11)}><h2>{L.t('tips')}</h2><Shots /></section>)}
      <div className="r" style={nth(12)}><CallCard /></div>
    </section>
  )
}
