import { useEffect, useRef, useState } from 'react'
import { Trash2 } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { allChecks, removeCheck, saveCheck, type Check } from '../lib/store'

export function History() {
  const L = useT()
  const [list, setList] = useState<Check[] | null>(null)
  const [gone, setGone] = useState<Check | null>(null)
  const timer = useRef(0)
  const load = () => allChecks().then(setList, () => setList([]))
  useEffect(() => { load(); return () => clearTimeout(timer.current) }, [])
  const drop = async (c: Check) => {
    await removeCheck(c.id); await load(); setGone(c)
    clearTimeout(timer.current); timer.current = window.setTimeout(() => setGone(null), 7000)
  }
  if (!list) return null
  return (
    <section className="history">
      <header className="lead"><h1>{L.t('history')}</h1>{!list.length && <p>{L.t('noChecksText')}</p>}</header>
      {!list.length && <a className="go" href="#/">{L.t('scan')}</a>}
      <ul>{list.map((c) => {
        const named = c.status === 'sure' || c.status === 'likely', d = CONDITIONS[c.ranked[0].id]
        return (
          <li key={c.id}>
            <a href={`#/result/${c.id}`}><img src={c.photo} alt="" width="84" height="84" />
              <span><b>{named ? L.name(c.ranked[0].id) : L.t('notSure')}</b><small>{L.crop(c.crop)}, {L.date(c.at)}</small>
                {named && <em className={`flag ${d.severity}`}>{L.t(d.severity)}</em>}</span></a>
            <button className="icon" aria-label={`${L.t('del')}: ${L.crop(c.crop)}, ${L.date(c.at)}`} onClick={() => drop(c)}><Trash2 /></button>
          </li>)
      })}</ul>
      {gone && <div className="toast" role="status">{L.t('deleted')}<button onClick={async () => { await saveCheck(gone); setGone(null); load() }}>{L.t('undo')}</button></div>}
    </section>
  )
}
