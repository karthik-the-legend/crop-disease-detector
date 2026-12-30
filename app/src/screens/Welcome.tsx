import { useState } from 'react'
import { CircleCheck, Lock, Volume2 } from 'lucide-react'
import { make, useT } from '../i18n'
import { speak } from '../lib/platform'
import { nth } from '../motion'
import { LANGS, type Lang } from '../strings'
import { Plant } from '../ui'

/** The phone's own language comes chosen, so most people only press Continue. */
export function Welcome({ choose }: { choose: (l: Lang) => void }) {
  const [l, set] = useState<Lang>(() => navigator.languages.map((x) => x.slice(0, 2)).find((x) => LANGS.some((y) => y.code === x)) as Lang ?? 'en')
  const [mute, setMute] = useState<Lang | null>(null), L = make(l)
  const hear = async (c: Lang) => { const X = make(c); set(c); setMute(null); if (!(await speak(`${X.t('appName')}. ${X.t('heroText')}`, X.bcp))) setMute(c) }
  return (
    <main className="welcome" lang={l}>
      <div className="brandline r"><img src="./icons/mark.svg" alt="" width="44" height="44" /><b>{L.t('appName')}</b></div>
      <div className="r" style={nth(1)}><Plant crop="Tomato" /></div>
      <h1 className="r" style={nth(2)}>{L.t('chooseLang')}</h1>
      <div className="pick r" style={nth(3)}>{LANGS.map((x) => <div key={x.code} lang={x.code}>
        <button aria-pressed={x.code === l} onClick={() => { set(x.code); setMute(null) }}>{x.name}{x.code === l && <CircleCheck className="ok" aria-hidden />}</button>
        <button className="icon" aria-label={`${make(x.code).t('listen')}: ${x.name}`} onClick={() => hear(x.code)}><Volume2 aria-hidden /></button></div>)}</div>
      {mute && <p className="note" role="status">{make(mute).t('noVoice')}</p>}
      <button className="go r" style={nth(4)} onClick={() => choose(l)}>{L.t('next')}</button>
    </main>
  )
}

/** Seen once, after the language is chosen. */
export function Hello({ next }: { next: (to: string) => void }) {
  const L = useT()
  return (
    <main className="hello">
      <header><button className="text" onClick={() => next('')}>{L.t('skip')}</button></header>
      <Plant crop="Cotton" alive />
      <div className="say">
        <h1 className="r">{L.t('homeTitle')}</h1>
        <p className="r" style={nth(1)}>{L.t('heroText')}</p>
        <p className="facts r" style={nth(2)}><Lock aria-hidden />{L.t('privacy')}</p>
        <button className="go r" style={nth(3)} onClick={() => next('check')}>{L.t('scan')}</button>
      </div>
    </main>
  )
}
