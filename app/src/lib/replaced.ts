import type { Check } from './store'

/** Checks that a later, clear answer about the same plant has replaced. An unsure photo replaces nothing. */
export const replaced = (list: Check[]) => new Set(list.filter((c) => c.prev && (c.status === 'sure' || c.status === 'likely')).map((c) => c.prev!))
