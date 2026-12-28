import { ChevronRight, Moon, Sun } from 'lucide-react'
import { CROPS, ONLY_HEALTHY } from '../diseases'
import { useT } from '../i18n'
import { nth, Stage, Words } from '../motion'
import { LANGS, type Lang } from '../strings'
import { theme as current } from '../theme'
import { cropIcon } from './Scan'

export const ThemeButton = ({ flip }: { flip: () => void }) => {
  const L = useT(), I = current() === 'dark' ? Moon : Sun
  return <button className="icon" onClick={flip} aria-label={L.t('theme')}><I aria-hidden /></button>
}

export function Welcome({ choose }: { choose: (l: Lang) => void }) {
  return (
    <main className="welcome">
      <Stage />
      <h1 className="r" style={nth(2)}>Crop Disease Detector</h1>
      <div className="langs">
        {LANGS.map((l, k) => <button key={l.code} lang={l.code} className="r" style={nth(3 + k)} onClick={() => choose(l.code)}>{l.name}</button>)}
      </div>
    </main>
  )
}

const BEAMS = [[8, 80, 0], [34, 130, .5], [60, 170, 1.1], [88, 140, .3], [114, 100, .9], [138, 60, 1.5]]
/** Seen once, after the language is chosen. */
export function Hello({ next, theme }: { next: (to: string) => void; theme: () => void }) {
  const L = useT(), all = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
  return (
    <main className="hello">
      <header className="r"><div className="crowd">{['Cotton', 'Rice', 'Tomato'].map((c) => <img key={c} src={cropIcon(c)} alt="" width="42" height="42" />)}</div>
        <b>{['Cotton', 'Rice', 'Tomato'].map(L.crop).join(', ')} +{all.length - 3}</b><ThemeButton flip={theme} /></header>
      <h1><Words text={L.t('homeTitle')} wait={260} step={120} last /></h1>
      <p className="r" style={nth(8)}>{L.t('privacy')}</p>
      <div className="beam" aria-hidden>{BEAMS.map(([left, height, d]) => <i key={left} style={{ left, height, animationDelay: `${d}s` }} />)}</div>
      {[1, 3, 3, 1].map((n, k) => <img key={k} className={`leaf l${k}`} src={`./plant/${n}.webp`} alt="" />)}
      <Stage />
      <button className="cta r" style={nth(8)} onClick={() => next(/^#\/(check|scan)/.test(location.hash) ? 'check' : '')}>{L.t('scan')}<i><ChevronRight aria-hidden /></i></button>
    </main>
  )
}
