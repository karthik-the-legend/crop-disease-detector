import type { Check } from './store'

/** Every check of the same plant, newest first. */
export function chain(list: Check[], id: string): Check[] {
  const ids = new Set([id])
  let size = 0
  while (ids.size !== size) { size = ids.size; for (const c of list) if (ids.has(c.id) || (c.prev && ids.has(c.prev))) { ids.add(c.id); if (c.prev) ids.add(c.prev) } }
  return list.filter((c) => ids.has(c.id))
}
