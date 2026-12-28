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
