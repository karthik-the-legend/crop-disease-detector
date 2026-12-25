import { useEffect, useMemo, useState } from 'react'
import { BookOpen, ClipboardList, ScanSearch, Settings as Gear } from 'lucide-react'
import { Lx, make } from './i18n'
import type { Lang } from './strings'
import { LANGS } from './strings'
import { warm } from './lib/engine'
import { Guide, GuidePage } from './screens/Guide'
import { History } from './screens/History'
import { Result } from './screens/Result'
import { Scan } from './screens/Scan'
import { Settings } from './screens/Settings'
import { Weather } from './screens/Weather'

export const go = (path: string, replace = false) => {
  if (replace) { history.replaceState(null, '', `#/${path}`); dispatchEvent(new HashChangeEvent('hashchange')) }
  else location.hash = `/${path}`
}

function useRoute() {
  const read = () => decodeURIComponent(location.hash.replace(/^#\/?/, '')).split('/')
  const [r, set] = useState(read)
  useEffect(() => {
    const f = () => { set(read()); scrollTo(0, 0) }
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  return r
}

export function App() {
  const [lang, setLang] = useState<Lang | null>(() => localStorage.getItem('lang') as Lang | null)
  const [page, arg] = useRoute()
  const L = useMemo(() => make(lang ?? 'en'), [lang])
  const choose = (l: Lang) => { localStorage.setItem('lang', l); setLang(l) }
  useEffect(() => { document.documentElement.lang = lang ?? 'en'; document.title = L.t('appName') }, [lang, L])
  useEffect(() => { warm() }, [])

  if (!lang) return <Welcome choose={choose} />

  const tabs = [
    { to: '', on: ['', 'scan', 'add', 'weather'].includes(page), icon: ScanSearch, label: L.t('scan') },
    { to: 'history', on: page === 'history' || page === 'result', icon: ClipboardList, label: L.t('history') },
    { to: 'guide', on: page === 'guide', icon: BookOpen, label: L.t('guide') },
    { to: 'settings', on: page === 'settings', icon: Gear, label: L.t('settings') },
  ]
  return (
    <Lx.Provider value={L}>
      <div className="shell">
        <nav className="tabs" aria-label={L.t('appName')}>
          <img className="mark" src="./icons/mark.svg" alt="" width="40" height="40" />
          {tabs.map(({ to, on, icon: I, label }) => (
            <a key={to} href={`#/${to}`} aria-current={on ? 'page' : undefined}><I aria-hidden /><span>{label}</span></a>
          ))}
        </nav>
        <main>
          {page === 'result' && arg ? <Result id={arg} key={arg} />
            : page === 'history' ? <History />
            : page === 'guide' ? (arg ? <GuidePage id={arg} /> : <Guide />)
            : page === 'settings' ? <Settings lang={lang} choose={choose} />
            : page === 'weather' ? <Weather />
            : <Scan key={`${page}/${arg}`} follow={page === 'scan' ? arg : undefined} add={page === 'add' ? arg : undefined} />}
        </main>
      </div>
    </Lx.Provider>
  )
}

function Welcome({ choose }: { choose: (l: Lang) => void }) {
  return (
    <main className="welcome">
      <img src="./icons/mark.svg" alt="" width="72" height="72" />
      <h1>Crop Disease Detector</h1>
      <div className="langs">
        {LANGS.map((l) => <button key={l.code} lang={l.code} onClick={() => choose(l.code)}>{l.name}</button>)}
      </div>
    </main>
  )
}
