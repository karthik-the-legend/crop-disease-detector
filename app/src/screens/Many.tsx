import { useEffect, useRef, useState } from 'react'
import { ImagePlus, ScanSearch, X } from 'lucide-react'
import type { QualityIssue } from '../decide'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { centreSquare, check, openPhoto } from '../lib/engine'
import { saveCheck } from '../lib/store'
import { Bar } from '../ui'
import { toCheck } from './Scan'

interface Item { file: File; url: string }
/** `label` null: checked, but not sure. `why`: it could not be checked at all. */
interface Row { url: string; label: string | null; id?: string; why?: QualityIssue | 'badFile' | 'modelFail' }
const MAX = 20

/** Several plants of one crop: choose the photos, then one line per condition, most common first. */
export function Many({ files, crop, close }: { files: File[]; crop: string; close: () => void }) {
  const L = useT(), more = useRef<HTMLInputElement>(null), live = useRef(true), made = useRef<string[]>([])
  const wrap = (f: File[]) => f.map((file) => { const url = URL.createObjectURL(file); made.current.push(url); return { file, url } })
  const [items, setItems] = useState<Item[]>([]), [rows, setRows] = useState<Row[] | null>(null)
  useEffect(() => { live.current = true; setItems(wrap(files)); return () => { live.current = false; made.current.forEach(URL.revokeObjectURL) } }, [files])

  async function run() {
    setRows([])
    for (const { file, url } of items) {
      if (!live.current) return
      let row: Row = { url, label: null, why: 'badFile' }
      try {
        const bmp = await openPhoto(file), sq = centreSquare(bmp); bmp.close()
        try {
          const o = await check(sq, crop)
          if (o.kind === 'ok') { const c = toCheck(o, crop, sq); await saveCheck(c).catch(() => undefined); row = { url: c.photo, id: c.id, label: 'top' in o.verdict ? o.verdict.top.id : null } }
          else row.why = o.issue
        } catch (e) { console.error(e); row.why = 'modelFail' }
      } catch { /* not a photo */ }
      if (live.current) setRows((r) => [...r!, row])
    }
  }

  if (!rows) return (
    <section className="many">
      <Bar title={`${L.crop(crop)}: ${items.length} ${L.t('photos')}`} back={close} />
      <p>{L.t('manyHint')}</p>
      <input ref={more} hidden type="file" accept="image/*" multiple data-testid="more" onChange={(e) => { const add = wrap([...e.target.files!]); e.target.value = ''; setItems((o) => [...o, ...add].slice(0, MAX)) }} />
      <ul className="grid4">{items.map((it, i) => <li key={it.url}><img src={it.url} alt={`${i + 1}`} /><button className="icon" aria-label={`${L.t('remove')} ${i + 1}`} onClick={() => setItems((o) => o.filter((x) => x !== it))}><X aria-hidden /></button></li>)}
        {items.length < MAX && <li><button className="addtile" onClick={() => more.current?.click()}><ImagePlus aria-hidden />{L.t('addPhotos')}</button></li>}</ul>
      <button className="go" disabled={!items.length} onClick={run}><ScanSearch aria-hidden />{L.t('checkAll')}</button>
    </section>
  )

  const read = rows.filter((r) => r.id), failed = rows.filter((r) => !r.id), groups = new Map<string | null, Row[]>()
  for (const r of read) groups.set(r.label, [...(groups.get(r.label) ?? []), r])
  const sorted = [...groups].sort((a, b) => Number(a[0] === null) - Number(b[0] === null) || b[1].length - a[1].length), done = rows.length === items.length
  return (
    <section className="many">
      <Bar title={`${L.crop(crop)}: ${items.length} ${L.t('photos')}`} back={close} />
      {!done && <p role="status">{L.t('checking')} ({rows.length + 1}/{items.length})<progress max={items.length} value={rows.length} aria-label={L.t('checking')} /></p>}
      {done && <p className="alert">{L.t('manyNote')}</p>}
      {sorted.map(([id, rs]) => (
        <article key={id ?? 'none'} className={`card tally ${id ? CONDITIONS[id].severity : 'none'}`}>
          <h2>{id ? L.name(id) : L.t('notSure')}<b>{rs.length}/{read.length}</b></h2>
          <div className="meter" aria-hidden><i style={{ width: `${rs.length / read.length * 100}%` }} /></div>
          <div className="strip">{rs.map((r) => <a key={r.id} href={`#/result/${r.id}`}><img src={r.url} alt={id ? L.name(id) : L.t('notSure')} width="72" height="72" /></a>)}</div>
        </article>))}
      {failed.length > 0 && <article className="card tally none failed"><h2>{L.t('notChecked')}<b>{failed.length}</b></h2>
        <ul className="grid4">{failed.map((r) => <li key={r.url}><img src={r.url} alt="" /><small>{L.t(r.why!)}</small></li>)}</ul></article>}
      {done && <button className="alt" onClick={close}>{L.t('many')}</button>}
    </section>
  )
}
