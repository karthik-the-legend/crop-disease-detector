import { useEffect, useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { CONDITIONS } from '../diseases'
import { useT } from '../i18n'
import { centreSquare, check, openPhoto } from '../lib/engine'
import { saveCheck } from '../lib/store'
import { toCheck } from './Scan'

interface Row { url: string; label: string | null; id?: string }

/** Several plants of one crop: one line per condition, longest first. */
export function Many({ files, crop, close }: { files: File[]; crop: string; close: () => void }) {
  const L = useT()
  const [rows, setRows] = useState<Row[]>([])
  useEffect(() => {
    let live = true
    ;(async () => {
      for (const f of files) {
        if (!live) return
        let row: Row = { url: '', label: null }
        try {
          const bmp = await openPhoto(f)
          const sq = centreSquare(bmp); bmp.close()
          const o = await check(sq, crop)
          if (o.kind === 'ok') {
            const c = toCheck(o, crop, sq)
            await saveCheck(c)
            row = { url: c.photo, id: c.id, label: 'top' in o.verdict ? o.verdict.top.id : null }
          } else row.url = sq.toDataURL('image/jpeg', 0.6)
        } catch (e) { console.error(e) }
        if (live) setRows((r) => [...r, row])
      }
    })()
    return () => { live = false }
  }, [files, crop])

  const groups = new Map<string | null, Row[]>()
  for (const r of rows) groups.set(r.label, [...(groups.get(r.label) ?? []), r])
  const sorted = [...groups].sort((a, b) => Number(a[0] === null) - Number(b[0] === null) || b[1].length - a[1].length)
  const done = rows.length === files.length

  return (
    <section className="many">
      <header className="bar"><button className="icon" onClick={close} aria-label={L.t('back')}><ArrowLeft /></button>
        <h1>{L.crop(crop)}: {files.length} {L.t('photos')}</h1></header>
      {!done && <p className="progress" role="status">{L.t('checking')} ({rows.length + 1}/{files.length})<progress max={files.length} value={rows.length} /></p>}
      {sorted.map(([id, rs]) => (
        <article key={id ?? 'none'} className={`tally ${id ? CONDITIONS[id].severity : 'none'}`}>
          <h2>{id ? L.name(id) : L.t('notSure')}<b>{rs.length}/{rows.length}</b></h2>
          <div className="meter"><i style={{ width: `${(rs.length / rows.length) * 100}%` }} /></div>
          <div className="strip">{rs.map((r, i) => r.id
            ? <a key={i} href={`#/result/${r.id}`}><img src={r.url} alt={id ? L.name(id) : L.t('notSure')} width="72" height="72" /></a>
            : r.url && <img key={i} src={r.url} alt={L.t('notSure')} width="72" height="72" />)}</div>
        </article>
      ))}
      {done && <p className="note">{L.t('manyNote')}</p>}
    </section>
  )
}
