import { ArrowLeft } from 'lucide-react'
import { CONDITIONS, CROPS, ONLY_HEALTHY, cropOf } from '../diseases'
import { useT } from '../i18n'
import { CallCard, refImg, Steps, Tools } from './Result'

export function Guide() {
  const L = useT()
  return (
    <section className="guide">
      <header className="lead"><h1>{L.t('guide')}</h1></header>
      {Object.keys(CROPS).filter((c) => !ONLY_HEALTHY.has(c)).map((c) => (
        <section key={c}><h2>{L.crop(c)}</h2>
          <ul>{Object.keys(CONDITIONS).filter((d) => cropOf(d) === c && !d.endsWith('healthy')).map((d) => (
            <li key={d}><a href={`#/guide/${encodeURIComponent(d)}`}><img loading="lazy" src={refImg(d)} alt="" width="160" height="160" /><span>{L.name(d)}</span></a></li>))}</ul>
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
      <div className="look"><div className="pair one"><figure><img src={refImg(id)} alt={L.name(id)} /></figure></div></div>
      <div className="say">
        <p className={`flag ${d.severity}`}>{L.t(d.severity)}</p>
        <h1>{L.name(id)}</h1>
        {d.kind !== 'healthy' && <p className="match"><span className="kind">{L.t(d.kind)}</span></p>}
        <p className="sign"><b>{L.t('lookFor')}</b> {L.pick(d.sign)}</p>
        <Tools L={L} top={id} />
        <Steps title={L.t('doNow')} ids={d.now} />
        {d.later.length > 0 && <Steps title={L.t('doLater')} ids={d.later} />}
        <CallCard />
      </div>
    </article>
  )
}
