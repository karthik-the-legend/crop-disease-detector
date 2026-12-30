import { useEffect, useState } from 'react'
import { MessageSquareWarning, Trash2 } from 'lucide-react'
import { useT } from '../i18n'
import { meta, type Meta } from '../lib/engine'
import { allChecks, removeAll } from '../lib/store'
import { dropShared } from '../lib/platform'
import { LANGS, type Lang } from '../strings'
import { on, paint, setTheme, theme, type Theme } from '../theme'
import { CallCard, Confirm, Listen, Seg } from '../ui'

const CREDITS = [
  ['PlantDoc (Singh et al., 2020), CC BY 4.0', 'https://github.com/pratikkayal/PlantDoc-Dataset'],
  ['Rice Leaf Disease Image Samples (Sethy et al.), CC BY 4.0', 'https://doi.org/10.17632/fwcj7stb8r.2'],
  ['SAR-CLD-2024 cotton leaves (Bishshash et al., 2024), CC BY 4.0', 'https://doi.org/10.17632/b3jy2p6k8w.2'],
  ['PlantVillage (Hughes & Salathé, 2015)', 'https://arxiv.org/abs/1511.08060'],
]
const LICENCES = [
  ['Manrope, SIL OFL 1.1', 'https://github.com/sharanda/manrope'], ['Inter, SIL OFL 1.1', 'https://github.com/rsms/inter'], ['Noto Sans, SIL OFL 1.1', 'https://github.com/notofonts'],
  ['ONNX Runtime, MIT', 'https://github.com/microsoft/onnxruntime'], ['React, MIT', 'https://github.com/facebook/react'], ['Capacitor, MIT', 'https://github.com/ionic-team/capacitor'], ['Lucide, ISC', 'https://github.com/lucide-icons/lucide'],
]
const Links = ({ of }: { of: string[][] }) => <ul className="credits">{of.map(([n, u]) => <li key={u}><a href={u} target="_blank" rel="noreferrer">{n}</a></li>)}</ul>

/** `only`: just the language choice, for the side bar on a computer. */
export function Settings({ lang, choose, only }: { lang: Lang; choose: (l: Lang) => void; only?: boolean }) {
  const L = useT()
  const [m, setM] = useState<Meta | null>(null), [n, setN] = useState<number | null>(null), [ask, setAsk] = useState(false), [, again] = useState(0)
  useEffect(() => { meta().then(setM, () => undefined); allChecks().then((x) => setN(x.length), () => setN(0)) }, [])
  const put = (k: string, v: string) => { localStorage.setItem(k, v); paint(); again((x) => x + 1) }
  const Switch = ({ k, text }: { k: 'big' | 'calm'; text: string }) => <label className="switch"><span>{text}</span><input type="checkbox" role="switch" checked={on(k)} onChange={(e) => put(k, e.target.checked ? '1' : '0')} /><i aria-hidden /></label>
  const languages = <section><h2>{L.t('language')}</h2>
    <div className="langs" role="radiogroup" aria-label={L.t('language')}>{LANGS.map((l) => <label key={l.code} lang={l.code}><input type="radio" name="lang" checked={l.code === lang} onChange={() => choose(l.code)} /><span>{l.name}</span></label>)}</div></section>
  if (only) return <section className="settings"><header className="head"><h1>{L.t('language')}</h1></header>{languages}</section>
  return (
    <section className="settings">
      <header className="head"><h1>{L.t('settings')}</h1></header>
      {languages}
      <section><h2>{L.t('looks')}</h2>
        <Seg<Theme> label={L.t('looks')} value={theme()} set={(t) => { setTheme(t); again((x) => x + 1) }} of={[['light', L.t('lightLook')], ['dark', L.t('darkLook')], ['phone', L.t('phoneLook')]]} />
        <Switch k="big" text={L.t('bigText')} /><Switch k="calm" text={L.t('lessMotion')} /></section>
      <section><h2>{L.t('voice')}</h2>
        <Seg label={L.t('voice')} value={localStorage.getItem('voice') === 'slow' ? 'slow' : 'normal'} set={(v) => put('voice', v)} of={[['slow', L.t('voiceSlow')], ['normal', L.t('voiceNormal')]]} />
        <Listen text={() => L.t('heroText')} /></section>
      <section><h2>{L.t('yourData')}</h2><p>{L.t('privacy')}</p><p>{L.t('placePriv')}</p>
        <dl className="info card"><div><dt>{L.t('saved')}</dt><dd>{n ?? ''}</dd></div></dl>
        <button className="alt warnbtn" disabled={!n} onClick={() => setAsk(true)}><Trash2 aria-hidden />{L.t('delAll')}</button></section>
      {m && <section className="acc"><h2>{L.t('accuracy')}</h2>
        <dl className="info card">
          <div><dt>{L.t('accField')}</dt><dd>{Math.round(m.metrics.field * 100)}%<small>{m.metrics.fieldPhotos} {L.t('photos')}</small></dd></div>
          <div><dt>{L.t('accSick')}</dt><dd>{Math.round(m.metrics.sick * 100)}%<small>{m.metrics.sickPhotos} {L.t('photos')}</small></dd></div>
          <div><dt>{L.t('accLab')}</dt><dd>{Math.round(m.metrics.lab * 100)}%<small>{m.metrics.labPhotos} {L.t('photos')}</small></dd></div>
          <div><dt>{L.t('modelVer')}</dt><dd>{m.version}</dd></div>
        </dl><p>{L.t('accNote')}</p></section>}
      <section><CallCard /><a className="row" href="https://github.com/karthik-the-legend/crop-disease-detector/issues" target="_blank" rel="noreferrer"><MessageSquareWarning aria-hidden /><span><b>{L.t('report')}</b><small>GitHub</small></span></a></section>
      <section><h2>{L.t('credits')}</h2><Links of={CREDITS} /></section>
      <section><h2>{L.t('licences')}</h2><Links of={LICENCES} /><p className="note">{L.t('appName')} {__APP__}</p></section>
      {ask && <Confirm title={L.t('delAll')} text={L.t('delAllAsk')} yes={L.t('delAll')} act={() => removeAll().then(() => { dropShared(); setN(0) })} close={() => setAsk(false)} />}
    </section>
  )
}
