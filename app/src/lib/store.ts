import { createStore, del, entries, get, set } from 'idb-keyval'
import type { Verdict } from '../decide'

export interface Leaf { ranked: { id: string; p: number }[]; mass: number; soft?: boolean; photo: string }
export interface Check {
  id: string; at: number; crop: string; status: Verdict['status']; ranked: { id: string; p: number }[]
  cam: number[]; photo: string; done: string[]; prev?: string
  mass?: number; soft?: boolean; leaves?: Leaf[]
}
const db = createStore('crop-checks', 'checks')
export const saveCheck = (c: Check) => set(c.id, c, db)
export const getCheck = (id: string) => get<Check>(id, db)
export const removeCheck = (id: string) => del(id, db)
export const allChecks = async () => (await entries<string, Check>(db)).map(([, v]) => v).sort((a, b) => b.at - a.at)
