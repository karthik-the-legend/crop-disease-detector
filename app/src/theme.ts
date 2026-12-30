import { flushSync } from 'react-dom'
import { still } from './motion'

export type Theme = 'light' | 'dark' | 'phone'
declare global { interface Window { Bars?: { dark(on: boolean): void } } }
const BAR = { light: '#f5f8f1', dark: '#091611' }, system = matchMedia('(prefers-color-scheme: dark)')

/** Light unless chosen otherwise: it is the readable one in sunlight. */
export const theme = (): Theme => { const t = localStorage.getItem('theme'); return t === 'dark' || t === 'phone' ? t : 'light' }
export const isDark = () => theme() === 'dark' || (theme() === 'phone' && system.matches)
export const on = (key: 'big' | 'calm') => localStorage.getItem(key) === '1'

/** Put the saved choices on the page. */
export function paint() {
  const root = document.documentElement, t = isDark() ? 'dark' : 'light'
  root.dataset.theme = t
  root.toggleAttribute('data-calm', on('calm'))
  if (on('big')) root.dataset.text = 'large'; else delete root.dataset.text
  // Text size set in the phone itself, measured as drawn (Android enlarges text without telling the page).
  const probe = document.createElement('i'); probe.style.cssText = 'position:absolute;visibility:hidden;font:1rem/1 sans-serif'; probe.textContent = 'M'
  root.append(probe); root.toggleAttribute('data-huge', probe.offsetHeight >= 24); probe.remove()
  document.querySelector('meta[name=theme-color]')?.setAttribute('content', BAR[t])
  window.Bars?.dark(t === 'dark')       // Android status and navigation bars (MainActivity)
}
system.addEventListener('change', paint)

/** Change what is on screen with a short cross-fade. */
export function swap(change: () => void) {
  if (!document.startViewTransition || still() || document.hidden) return void flushSync(change)
  document.startViewTransition(() => flushSync(change)).ready.catch(() => undefined)
}
export function setTheme(t: Theme) { localStorage.setItem('theme', t); paint() }
