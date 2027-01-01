import { Component, useEffect, useMemo, useState, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { BookOpen, CloudSun, History as Past, House, Languages, ListChecks, ScanLine, Settings as Gear, WifiOff } from 'lucide-react'
import { Lx, make } from './i18n'
import { LANGS, type Lang } from './strings'
import { CallCard } from './ui'
import { warm } from './lib/engine'
import { swap } from './theme'
import { Explore } from './screens/Explore'
import { Guide, GuidePage } from './screens/Guide'
import { History } from './screens/History'
import { Home } from './screens/Home'
import { Plan } from './screens/Plan'
import { Plant } from './screens/Plant'
import { Result } from './screens/Result'
import { PICK, Scan } from './screens/Scan'
import { Settings } from './screens/Settings'
import { Weather } from './screens/Weather'
import { Hello, Welcome } from './screens/Welcome'

export const go = (path: string, replace = false) => {
  if (replace) { history.replaceState(null, '', `#/${path}`); dispatchEvent(new HashChangeEvent('hashchange')) }
  else location.hash = `/${path}`
}

function useRoute() {
  const read = () => location.hash.replace(/^#\/?/, '').split('/').map((x) => { try { return decodeURIComponent(x) } catch { return x } })
  const [r, set] = useState(read)
  // The website links here with a crop already chosen: #/check/Rice
  if (r[0] === 'check' && PICK.includes(r[1])) { localStorage.setItem('crop', r[1]); r[1] = '' }
  useEffect(() => {
    // At once, without a cross-fade: that held the screen still while the next one was drawn.
    const f = () => { flushSync(() => set(read())); scrollTo(0, 0) }
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  return r
}
function useOnline() {
  const [on, set] = useState(navigator.onLine)
  useEffect(() => { const f = () => set(navigator.onLine); addEventListener('online', f); addEventListener('offline', f); return () => { removeEventListener('online', f); removeEventListener('offline', f) } }, [])
  return on
}

/** If a screen breaks, the way home and the phone number must still be there. */
class Safe extends Component<{ children: ReactNode; text: string; home: string }, { bad: boolean }> {
  state = { bad: false }
  static getDerivedStateFromError = () => ({ bad: true })
  render() { return this.state.bad ? <section className="head"><p className="alert" role="alert">{this.props.text}</p><a className="go" href="#/">{this.props.home}</a><CallCard /></section> : this.props.children }
}

export function App() {
  const [lang, setLang] = useState<Lang | null>(() => LANGS.find((l) => l.code === localStorage.getItem('lang'))?.code ?? null)
  const [hello, setHello] = useState(false)
  const [page, arg] = useRoute(), online = useOnline()
  const L = useMemo(() => make(lang ?? 'en'), [lang])
  const choose = (l: Lang) => { localStorage.setItem('lang', l); setLang(l) }
  useEffect(() => { document.documentElement.lang = lang ?? 'en'; document.title = L.t('appName') }, [lang, L])
  useEffect(() => { warm() }, [])

  const tabs = [
    { to: '', on: page === '', icon: House, label: L.t('home') },
    { to: 'check', on: ['check', 'scan', 'add'].includes(page), icon: ScanLine, label: L.t('scan') },
    { to: 'history', on: page === 'history' || page === 'result', icon: Past, label: L.t('history') },
    { to: 'plan', on: page === 'plan' || page === 'plant', icon: ListChecks, label: L.t('doNow') },
  ], wide = [
    { to: 'guide', on: page === 'guide' || page === 'explore', icon: BookOpen, label: L.t('guide') },
    { to: 'weather', on: page === 'weather', icon: CloudSun, label: L.t('weather') },
    { to: 'language', on: page === 'language', icon: Languages, label: L.t('language') },
    { to: 'settings', on: page === 'settings', icon: Gear, label: L.t('settings') },
  ]
  const tab = (extra = '') => ({ to, on, icon: I, label }: typeof tabs[number]) => <a key={to} className={extra} href={`#/${to}`} aria-current={on ? 'page' : undefined}><I aria-hidden /><span>{label}</span></a>
  return (
    <Lx.Provider value={L}>
      {!lang ? <Welcome choose={(l) => swap(() => { choose(l); setHello(true) })} />
        : hello ? <Hello next={(to) => { history.replaceState(null, '', `#/${to}`); swap(() => { setHello(false); dispatchEvent(new HashChangeEvent('hashchange')) }) }} />
        : <div className="shell">
          <nav className="tabs" aria-label={L.t('appName')}>
            <div className="brand"><img src="./icons/mark.svg" alt="" width="40" height="40" />{L.t('appName')}</div>
            {tabs.map(tab())}<hr className="wide" />{wide.map(tab('wide'))}
          </nav>
          <main>
            {!online && <p className="net" role="status"><WifiOff aria-hidden />{L.t('offline')}</p>}
            <Safe key={`${page}/${arg}`} text={L.t('modelFail')} home={L.t('home')}>{page === 'result' && arg ? <Result id={arg} key={arg} />
              : page === 'history' ? <History />
              : page === 'plan' ? <Plan />
              : page === 'plant' && arg ? <Plant id={arg} key={arg} />
              : page === 'guide' ? (arg ? <GuidePage id={arg} key={arg} /> : <Guide />)
              : page === 'explore' ? <Explore id={arg ?? ''} key={arg} />
              : page === 'settings' || page === 'language' ? <Settings lang={lang} choose={choose} only={page === 'language'} key={page} />
              : page === 'weather' ? <Weather />
              : ['check', 'scan', 'add'].includes(page) ? <Scan key={`${page}/${arg}`} follow={page === 'scan' ? arg : undefined} add={page === 'add' ? arg : undefined} now={page === 'check' && arg === 'camera'} />
              : <Home />}</Safe>
          </main>
        </div>}
    </Lx.Provider>
  )
}
