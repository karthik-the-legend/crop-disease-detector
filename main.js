// Language: the same `lang` key the app uses, so the app opens in the language chosen here. It never leaves the device.
const root = document.currentScript.src.replace(/main\.js.*$/, '')
for (const a of document.querySelectorAll('.lang a')) a.addEventListener('click', () => { try { localStorage.setItem('lang', a.lang) } catch { /* private mode: the page still works */ } })

// Escape or a tap elsewhere closes the language list.
const drop = document.querySelector('.drop')
addEventListener('click', (e) => { if (!drop.contains(e.target)) drop.open = false })
addEventListener('keydown', (e) => { if (e.key === 'Escape' && drop.open) { drop.open = false; drop.querySelector('summary').focus() } })

// Keep every page of this language, the help numbers included, for when there is no signal.
if ('serviceWorker' in navigator) addEventListener('load', async () => {
  try {
    await navigator.serviceWorker.register(`${root}sw.js`)
    const { active } = await navigator.serviceWorker.ready
    active.postMessage([location.href.split('#')[0], ...[...document.querySelectorAll('.links a, .lang a')].map((a) => a.href), ...performance.getEntriesByType('resource').map((r) => r.name)])
  } catch { /* the page works without it */ }
})

// How to use: press a step to see its screen (wide screens; elsewhere every screen is already shown).
const walk = document.querySelector('.walk')
if (walk) {
  const steps = [...walk.children], show = (n) => steps.forEach((s, i) => { s.classList.toggle('on', i === n); s.querySelector('button').setAttribute('aria-pressed', i === n) })
  steps.forEach((s, i) => { const h = s.querySelector('h2'), b = document.createElement('button'); b.type = 'button'; b.append(...h.childNodes); h.append(b); s.addEventListener('click', () => show(i)); b.addEventListener('focus', () => show(i)) })
  walk.classList.add('live'); show(0)
}

// Crops: find by crop or disease, in this language or English.
const find = document.querySelector('.find')
if (find) {
  const items = [...document.querySelectorAll('[data-find]')]; find.hidden = false
  find.querySelector('input').addEventListener('input', (e) => { const q = e.target.value.trim().toLowerCase(); let n = 0; for (const i of items) { i.hidden = !i.dataset.find.includes(q); n += !i.hidden } document.querySelector('.none').hidden = n > 0 })
}

// First page: the plant can be turned. Only on wide screens, only when idle, and never needed: the still picture stays if anything fails.
const bloom = document.querySelector('.bloom')
if (bloom && matchMedia('(min-width: 1041px)').matches && !navigator.connection?.saveData) addEventListener('load', () => setTimeout(async () => {
  try {
    const { plant3d, breeze } = await import(`${root}plant.js`), c = document.createElement('canvas'); c.setAttribute('aria-hidden', 'true'); bloom.append(c)
    const p = plant3d(c); if (!p) return c.remove()
    p.show(bloom.dataset.crop); p.size(); p.view.yaw = -.35
    const draw = () => p.draw(0, 0); draw(); bloom.classList.add('live')
    let x = null
    bloom.addEventListener('pointerdown', (e) => { x = e.clientX; bloom.setPointerCapture(e.pointerId) }); bloom.addEventListener('pointerup', () => { x = null }); bloom.addEventListener('pointercancel', () => { x = null })
    bloom.addEventListener('pointermove', (e) => { if (x === null) return; p.view.yaw += (e.clientX - x) / 130; x = e.clientX; requestAnimationFrame(draw) })
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) breeze(p, 12)
  } catch { /* the still picture is enough */ }
}, 600))
