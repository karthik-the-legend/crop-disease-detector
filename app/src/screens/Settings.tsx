import { useEffect, useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { useT } from '../i18n'
import { meta, type Meta } from '../lib/engine'
import { LANGS, type Lang } from '../strings'
import { nth, Words } from '../motion'
import { ThemeButton } from './Welcome'
import { CallCard } from './Result'

const CREDITS = [
  ['PlantDoc (Singh et al., 2020), CC BY 4.0', 'https://github.com/pratikkayal/PlantDoc-Dataset'],
  ['Rice Leaf Disease Image Samples (Sethy et al.), CC BY 4.0', 'https://doi.org/10.17632/fwcj7stb8r.2'],
  ['SAR-CLD-2024 cotton leaves (Bishshash et al., 2024), CC BY 4.0', 'https://doi.org/10.17632/b3jy2p6k8w.2'],
  ['Fluent Emoji crop pictures, Microsoft, MIT', 'https://github.com/microsoft/fluentui-emoji'],
  ['PlantVillage (Hughes & Salathé, 2015)', 'https://arxiv.org/abs/1511.08060'],
]

export function Settings({ lang, choose, theme }: { lang: Lang; choose: (l: Lang) => void; theme: () => void }) {
  const L = useT()
  const [m, setM] = useState<Meta | null>(null)
  useEffect(() => { meta().then(setM, () => undefined) }, [])
  return (
    <section className="settings">
      <header className="head"><button className="icon narrow" onClick={() => history.back()} aria-label={L.t('back')}><ArrowLeft /></button><h1><Words text={L.t('settings')} wait={100} /></h1><p>{L.t('privacy')}</p></header>
      <fieldset className="r" style={nth(2)}><legend>{L.t('language')}</legend>
        <div className="langs">{LANGS.map((l) => (
          <label key={l.code} lang={l.code}><input type="radio" name="lang" checked={l.code === lang} onChange={() => choose(l.code)} /><span>{l.name}</span></label>))}</div></fieldset>
      <div className="switch r" style={nth(3)}><b>{L.t('theme')}</b><ThemeButton flip={theme} /></div>
      {m && <section className="acc r" style={nth(4)}><h2>{L.t('accuracy')}</h2>
        <dl>
          <div><dt>{L.t('accField')}</dt><dd>{Math.round(m.metrics.field * 100)}%<small>{m.metrics.fieldPhotos} {L.t('photos')}</small></dd></div>
          <div><dt>{L.t('accSick')}</dt><dd>{Math.round(m.metrics.sick * 100)}%<small>{m.metrics.sickPhotos} {L.t('photos')}</small></dd></div>
          <div><dt>{L.t('accLab')}</dt><dd>{Math.round(m.metrics.lab * 100)}%<small>{m.metrics.labPhotos} {L.t('photos')}</small></dd></div>
        </dl><p>{L.t('accNote')}</p></section>}
      <CallCard />
      <section><h2>{L.t('credits')}</h2><ul className="credits">{CREDITS.map(([n, u]) => <li key={u}><a href={u} target="_blank" rel="noreferrer">{n}</a></li>)}</ul></section>
    </section>
  )
}
