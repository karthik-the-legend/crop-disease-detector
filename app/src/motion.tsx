import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { wake } from './lib/plant'

/** Place in the queue: things on a screen arrive one after another, 75 ms apart. */
export const nth = (n: number) => ({ '--n': n }) as CSSProperties
export const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches

/** Text that comes into focus word by word. `last` colours the final word. */
export function Words({ text, wait = 0, step = 75, last }: { text: string; wait?: number; step?: number; last?: boolean }) {
  const w = text.split(/(?<= )/)
  return <>{w.map((x, k) => <span key={k + x} className={`wd${last && k === w.length - 1 ? ' hi' : ''}`} style={{ '--w': `${wait + k * step}ms` } as CSSProperties}>{x}</span>)}</>
}

/** A number that counts to its value. */
export function Count({ to, from = 0, ms = 900 }: { to: number; from?: number; ms?: number }) {
  const [v, set] = useState(() => still() ? to : from), at = useRef(v)
  useEffect(() => {
    if (still()) { at.current = to; return set(to) }
    const a = at.current, t0 = performance.now()
    let id = requestAnimationFrame(function f(t) {
      const p = Math.min(1, Math.max(0, (t - t0) / ms))
      at.current = a + (to - a) * (1 - (1 - p) ** 4); set(at.current)
      if (p < 1) id = requestAnimationFrame(f)
    })
    return () => cancelAnimationFrame(id)
  }, [to, ms])
  return <>{Math.round(v)}</>
}

/** Where the plant stands on this screen. */
export function Stage({ droop, sky }: { droop?: number; sky?: string }) {
  useEffect(wake)
  return <div className="stage" data-plant data-droop={droop} data-sky={sky} />
}
