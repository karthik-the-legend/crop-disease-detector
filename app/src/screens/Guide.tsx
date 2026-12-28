import { useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { CONDITIONS, CROPS, ONLY_HEALTHY, cropOf } from '../diseases'
import { useT } from '../i18n'
import { nth, Words } from '../motion'
import { CallCard, refImg, Steps, Tools, Verdict } from './Result'
import { cropIcon } from './Scan'

export function Guide() {
  const L = useT()
  const all = Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c))
  const [only, setOnly] = useState(() => sessionStorage.getItem('guide') ?? '')
  const pick = (c: string) => { setOnly(c); sessionStorage.setItem('guide', c) }
  return (
    <section className="guide">
      <header className="head"><button className="icon narrow" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft aria-hidden /></button><h1><Words text={L.t('guide')} wait={100} /></h1><p className="r" style={nth(1)}>{L.t('guideHint')}</p></header>
      <div className="chips r" style={nth(2)} role="group" aria-label={L.t('whichCrop')}>
        <button aria-pressed={!only} onClick={() => pick('')}>{L.t('all')}</button>
        {all.map((c) => <button key={c} aria-pressed={only === c} onClick={() => pick(c)}><img src={cropIcon(c)} alt="" width="28" height="28" />{L.crop(c)}</button>)}
      </div>
      {all.filter((c) => !only || c === only).map((c, k) => (
        <section key={c} className="r" style={nth(Math.min(k, 3) + 3)}><h2>{L.crop(c)}</h2>
          <ul>{Object.keys(CONDITIONS).filter((d) => cropOf(d) === c && !d.endsWith('healthy')).map((d) => (
            <li key={d}><a href={`#/guide/${encodeURIComponent(d)}`}><img loading="lazy" src={refImg(d)} alt="" width="160" height="160" /><span className={`dot ${CONDITIONS[d].severity}`}>{L.name(d)}</span></a></li>))}</ul>
        </section>))}
    </section>
  )
}

export function GuidePage({ id }: { id: string }) {
  const L = useT()
  const d = CONDITIONS[id]
  if (!d) return <Guide />
  return (
    <article className="result">
      <header className="bar"><button className="icon" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft /></button><span>{L.crop(cropOf(id))}</span></header>
      <div className="look"><div className="sq"><img src={refImg(id)} alt={L.name(id)} /></div></div>
      <Verdict id={id} title={L.name(id)} sign={L.pick(d.sign)} />
      <div className="say">
        <Tools L={L} top={id} />
        <Steps title={L.t('doNow')} ids={d.now} />
        {d.later.length > 0 && <Steps title={L.t('doLater')} ids={d.later} />}
        <CallCard />
      </div>
    </article>
  )
}
