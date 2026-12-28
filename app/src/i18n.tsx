import { createContext, useContext } from 'react'
import type { L5 } from './actions'
import { ACTIONS, type ActionId } from './actions'
import { CONDITIONS, CROPS, cropOf } from './diseases'
import { LANGS, S, type Key, type Lang } from './strings'

export function make(lang: Lang) {
  const i = LANGS.findIndex((l) => l.code === lang)
  const pick = (v: L5) => v[i]
  return {
    lang, bcp: LANGS[i].bcp, pick,
    t: (k: Key, crop?: string) => pick(S[k]).replace('{crop}', crop ? pick(CROPS[crop]) : ''),
    crop: (c: string) => pick(CROPS[c]),
    name: (id: string) => pick(CONDITIONS[id].name),
    full: (id: string) => `${pick(CROPS[cropOf(id)])}: ${pick(CONDITIONS[id].name)}`.replaceAll('\u00ad', ''),
    act: (a: ActionId) => pick(ACTIONS[a]),
    /** "3 days", "7 am": worded by the phone itself, so nothing here needs translating. */
    days: (n: number) => new Intl.NumberFormat(LANGS[i].bcp, { style: 'unit', unit: 'day', unitDisplay: 'long' }).format(n),
    clock: (h: number) => new Date(2000, 0, 1, h).toLocaleTimeString(LANGS[i].bcp, { hour: 'numeric', hour12: true }),
    date: (ms: number) => new Date(ms).toLocaleDateString(LANGS[i].bcp, { day: 'numeric', month: 'short', year: 'numeric' }),
  }
}
export type T = ReturnType<typeof make>
export const Lx = createContext<T>(make('en'))
export const useT = () => useContext(Lx)
