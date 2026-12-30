import { clear, createStore, del, entries, get, set } from 'idb-keyval'
import type { Verdict } from '../decide'

export interface Leaf { ranked: { id: string; p: number }[]; mass: number; soft?: boolean; photo: string }
export interface Check {
  id: string; at: number; crop: string; status: Verdict['status']; ranked: { id: string; p: number }[]
  cam: number[]; photo: string; done: string[]; prev?: string
  mass?: number; soft?: boolean; leaves?: Leaf[]
  /** The farmer's own name for the plant or field. */
  label?: string
}
const db = createStore('crop-checks', 'checks')
export const saveCheck = (c: Check) => set(c.id, c, db)
export const getCheck = (id: string) => get<Check>(id, db)

/** The last answer is also held for this visit, in case the phone is full. Deleting must reach that copy too. */
const forget = (id?: string) => { if (!id || (JSON.parse(sessionStorage.getItem('last') ?? 'null') as Check | null)?.id === id) sessionStorage.removeItem('last') }
/** Later checks of the same plant are tied to the check before the deleted one, so its timeline stays whole. Returns them, for undo. */
export async function removeCheck(c: Check): Promise<Check[]> {
  const after = (await allChecks()).filter((x) => x.prev === c.id)
  for (const x of after) await saveCheck({ ...x, prev: c.prev })
  await del(c.id, db); forget(c.id)
  return after
}
export async function restoreCheck(c: Check, after: Check[]) { await saveCheck(c); for (const x of after) await saveCheck(x) }
export const removeAll = async () => { await clear(db); forget() }
export const allChecks = async () => (await entries<string, Check>(db)).map(([, v]) => v).sort((a, b) => b.at - a.at)
