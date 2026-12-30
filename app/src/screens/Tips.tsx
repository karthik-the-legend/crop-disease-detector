import { useEffect, useRef } from 'react'
import { Camera, Check, ChevronDown, X } from 'lucide-react'
import { useT, type T } from '../i18n'
import type { Key } from '../strings'
import { Listen } from '../ui'
import { refImg } from './Result'

const SHOTS: { kind: string; label: Key }[] = [
  { kind: 'good', label: 'tipGood' }, { kind: 'far', label: 'tipFar' }, { kind: 'blur', label: 'tipBlur' }, { kind: 'dark', label: 'tipDark' },
]
/** One right way and three wrong ways, shown with the same leaf so words are not needed. */
export function Shots() {
  const L = useT()
  return <ul className="shots">{SHOTS.map(({ kind, label }) => (
    <li key={kind} className={kind}><div><img src={refImg('Tomato___Septoria_leaf_spot')} alt="" width="160" height="160" loading="lazy" /></div>
      <span>{kind === 'good' ? <Check aria-hidden /> : <X aria-hidden />}{L.t(label)}</span></li>))}</ul>
}
const aloud = (L: T) => [L.t('tips'), L.t('heroText'), L.t('camHint'), L.t('fitHint')].join('. ')
export function Tips() {
  const L = useT()
  return <details className="tips card"><summary>{L.t('tips')}<ChevronDown aria-hidden /></summary><Shots /><Listen text={() => aloud(L)} /></details>
}
/** Shown once, before the first photo. */
export function TipsSheet({ close, shoot }: { close: () => void; shoot: () => void }) {
  const L = useT(), ref = useRef<HTMLDialogElement>(null)
  useEffect(() => { ref.current!.showModal() }, [])
  return (
    <dialog ref={ref} className="sheet" aria-labelledby="tips-title" onClose={close} onClick={(e) => { if (e.target === ref.current) ref.current.close() }}>
      <h2 id="tips-title">{L.t('tips')}</h2><Shots />
      <div className="acts"><button className="go" autoFocus onClick={() => { ref.current!.close(); shoot() }}><Camera aria-hidden />{L.t('takePhoto')}</button><Listen text={() => aloud(L)} /></div>
    </dialog>
  )
}
