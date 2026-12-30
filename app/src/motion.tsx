import type { CSSProperties } from 'react'

/** Place in the queue: things on a screen arrive one shortly after another. */
export const nth = (n: number) => ({ '--n': n }) as CSSProperties
export const still = () => document.documentElement.hasAttribute('data-calm') || matchMedia('(prefers-reduced-motion: reduce)').matches
