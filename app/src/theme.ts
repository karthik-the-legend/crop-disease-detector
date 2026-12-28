import { flushSync } from 'react-dom'
import { heart } from './lib/plant'
import { still } from './motion'

export type Theme = 'light' | 'dark'
declare global { interface Window { Bars?: { dark(on: boolean): void } } }
const BAR = { light: '#eaf5dc', dark: '#0a130e' }

/** Light unless chosen otherwise: it is the readable one in sunlight. */
export const theme = (): Theme => localStorage.getItem('theme') === 'dark' ? 'dark' : 'light'
export function paint(t = theme()) {
  document.documentElement.dataset.theme = t
  document.querySelector('meta[name=theme-color]')?.setAttribute('content', BAR[t])
  window.Bars?.dark(t === 'dark')       // Android status and navigation bars (MainActivity)
}

/** Swap what is on screen. `at` opens the new screen as a circle from that point; otherwise the old one blurs away. */
export function swap(change: () => void, at?: { x: number; y: number } | null) {
  const root = document.documentElement
  if (!document.startViewTransition || still() || document.hidden) return void flushSync(change)
  root.classList.toggle('circle', !!at)
  if (at) { root.style.setProperty('--cx', `${at.x}px`); root.style.setProperty('--cy', `${at.y}px`) }
  const v = document.startViewTransition(() => flushSync(change))
  v.finished.finally(() => root.classList.remove('circle'))
  v.ready.catch(() => undefined)
}
export function flip(redraw: () => void) {
  const t = theme() === 'dark' ? 'light' : 'dark'
  localStorage.setItem('theme', t)
  swap(() => { paint(t); redraw() }, heart() ?? { x: innerWidth / 2, y: innerHeight / 3 })
}
