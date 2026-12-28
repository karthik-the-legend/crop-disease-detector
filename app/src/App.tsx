import { useEffect, useMemo, useRef, useState } from 'react'
import { ChartLine, House, ListChecks, ScanLine } from 'lucide-react'
import { Lx, make } from './i18n'
import type { Lang } from './strings'
import { warm } from './lib/engine'
import { mount } from './lib/plant'
import { flip, swap } from './theme'
import { Guide, GuidePage } from './screens/Guide'
import { History } from './screens/History'
import { Home } from './screens/Home'
import { Plan } from './screens/Plan'
import { Plant } from './screens/Plant'
import { Result } from './screens/Result'
import { Scan } from './screens/Scan'
import { Settings } from './screens/Settings'
import { Weather } from './screens/Weather'
import { Hello, Welcome } from './screens/Welcome'

export const go = (path: string, replace = false) => {
  if (replace) { history.replaceState(null, '', `#/${path}`); dispatchEvent(new HashChangeEvent('hashchange')) }
  else location.hash = `/${path}`
}

/** The tab just pressed: its screen opens as a circle from there. */
let pressed: { x: number; y: number; t: number } | null = null
addEventListener('click', (e) => {
  const a = (e.target as Element).closest?.('.tabs a')
  if (a) { const r = a.getBoundingClientRect(); pressed = { x: r.left + r.width / 2, y: r.top + r.height / 2, t: Date.now() } }
}, true)

function useRoute() {
  const read = () => decodeURIComponent(location.hash.replace(/^#\/?/, '')).split('/')
  const [r, set] = useState(read)
  useEffect(() => {
    const f = () => {
      swap(() => { set(read()); scrollTo(0, 0) }, pressed && Date.now() - pressed.t < 400 ? pressed : null)
      pressed = null
    }
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  return r
}

export function App() {
  const [lang, setLang] = useState<Lang | null>(() => localStorage.getItem('lang') as Lang | null)
  const [hello, setHello] = useState(false)
  const [look, setLook] = useState(0)
  const [page, arg] = useRoute()
  const L = useMemo(() => make(lang ?? 'en'), [lang])
  const choose = (l: Lang) => { localStorage.setItem('lang', l); setLang(l) }
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => { document.documentElement.lang = lang ?? 'en'; document.title = L.t('appName') }, [lang, L])
  useEffect(() => { warm(); mount(canvas.current); return () => mount(null) }, [])

  const tabs = [
    { to: '', on: page === '', icon: House, label: L.t('home') },
    { to: 'check', on: ['check', 'scan', 'add'].includes(page), icon: ScanLine, label: L.t('scan') },
    { to: 'history', on: page === 'history' || page === 'result', icon: ChartLine, label: L.t('history') },
    { to: 'plan', on: page === 'plan' || page === 'plant', icon: ListChecks, label: L.t('doNow') },
  ]
  const theme = () => flip(() => setLook((n) => n + 1))
  return (
    <Lx.Provider value={L}>
      <canvas ref={canvas} className="plant" aria-hidden />
      {!lang ? <Welcome choose={(l) => swap(() => { choose(l); setHello(true) })} />
        : hello ? <Hello theme={theme} key={look} next={(to) => { history.replaceState(null, '', `#/${to}`); swap(() => { setHello(false); dispatchEvent(new HashChangeEvent('hashchange')) }) }} />
        : <div className="shell">
          <nav className="tabs" aria-label={L.t('appName')}>
            <img className="mark" src="./icons/mark.svg" alt="" width="40" height="40" />
            {tabs.map(({ to, on, icon: I, label }) => (
              <a key={to} href={`#/${to}`} aria-current={on ? 'page' : undefined} aria-label={label}><I aria-hidden /><span>{label}</span></a>
            ))}
          </nav>
          <main key={look}>
            {page === 'result' && arg ? <Result id={arg} key={arg} />
              : page === 'history' ? <History />
              : page === 'plan' ? <Plan />
              : page === 'plant' && arg ? <Plant id={arg} key={arg} />
              : page === 'guide' ? (arg ? <GuidePage id={arg} /> : <Guide />)
              : page === 'settings' ? <Settings lang={lang} choose={choose} theme={theme} />
              : page === 'weather' ? <Weather />
              : ['check', 'scan', 'add'].includes(page) ? <Scan key={`${page}/${arg}`} follow={page === 'scan' ? arg : undefined} add={page === 'add' ? arg : undefined} />
              : <Home theme={theme} />}
          </main>
        </div>}
    </Lx.Provider>
  )
}
