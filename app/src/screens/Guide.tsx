import { useState } from 'react'
import { ScanLine, Sprout, ZoomIn } from 'lucide-react'
import { CONDITIONS, cropOf } from '../diseases'
import { useT } from '../i18n'
import { Bar, CallCard, Seek, Zoomer } from '../ui'
import { refImg, Steps, Tools, Verdict } from './Result'
import { CropChips, PICK } from './Scan'

export function Guide() {
  const L = useT()
  const [only, setOnly] = useState(() => sessionStorage.getItem('guide') ?? ''), [find, setFind] = useState('')
  const pick = (c: string) => { setOnly(c); sessionStorage.setItem('guide', c) }, q = find.trim().toLowerCase()
  const groups = PICK.filter((c) => !only || c === only).map((c) => [c, Object.keys(CONDITIONS).filter((d) => cropOf(d) === c && !d.endsWith('healthy') && (!q || [L.crop(c), ...CONDITIONS[d].name].some((n) => n.replaceAll('\u00ad', '').toLowerCase().includes(q))))] as const).filter(([, d]) => d.length)
  return (
    <section className="guide">
      <header className="head"><h1>{L.t('guide')}</h1><p>{L.t('guideHint')}</p></header>
      <Seek value={find} set={setFind} label={L.t('searchGuide')} />
      <CropChips value={only} set={pick} all />
      {!groups.length && <p role="status">{L.t('nothing')}</p>}
      {groups.map(([c, list]) => (
        <section key={c} className="stack part"><div className="cropband"><h2>{L.crop(c)} ({list.length})</h2><a className="text" href={`#/explore/${encodeURIComponent(c)}`} aria-label={`${L.t('explore')}: ${L.crop(c)}`}><Sprout aria-hidden />3D</a></div>
          <ul className="lib">{list.map((d) => <li key={d}><a href={`#/guide/${encodeURIComponent(d)}`}><img loading="lazy" src={refImg(d)} alt="" width="200" height="178" /><span><b>{L.name(d)}</b><em className={`flag ${CONDITIONS[d].severity}`}>{L.t(CONDITIONS[d].severity)}</em></span></a></li>)}</ul>
        </section>))}
    </section>
  )
}

/** A page to learn from. It says so, and never looks like an answer about the reader's own leaf. */
export function GuidePage({ id }: { id: string }) {
  const L = useT(), [big, setBig] = useState(false), d = CONDITIONS[id]
  if (!d) return <Guide />
  const crop = cropOf(id)
  return (
    <article className="result learn">
      <Bar title={<>{L.t('guide')} <small>{L.crop(crop)}</small></>} />
      <div className="look"><div className="pic"><img src={refImg(id)} alt={`${L.t('example')}: ${L.name(id)}`} /><span className="tagged">{L.t('example')}</span><button className="icon mag" aria-label={L.t('enlarge')} onClick={() => setBig(true)}><ZoomIn aria-hidden /></button></div>
        <p className="note">{L.t('learnNote')}</p></div>
      <div className="say">
        <Verdict id={id} title={L.name(id)} sign={L.pick(d.sign)} />
        <Tools L={L} top={id} />
        <Steps title={L.t('doNow')} ids={d.now} />
        {d.later.length > 0 && <Steps title={L.t('doLater')} ids={d.later} />}
        <a className="go" href="#/check" onClick={() => localStorage.setItem('crop', crop)}><ScanLine aria-hidden />{L.t('scan')}: {L.crop(crop)}</a>
        <a className="alt" href={`#/explore/${encodeURIComponent(crop)}`}><Sprout aria-hidden />{L.t('explore')}</a>
        <CallCard />
        <a className="note text" href="#/settings">{L.t('credits')}</a>
      </div>
      {big && <Zoomer src={refImg(id)} alt={L.name(id)} close={() => setBig(false)} />}
    </article>
  )
}
