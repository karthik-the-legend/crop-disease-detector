// Offline copy of the website. The app in app/ has its own worker, and the APK is never cached.
const NAME = 'site-__VERSION__'
self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (e) => e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((n) => n.startsWith('site-') && n !== NAME).map((n) => caches.delete(n)))).then(() => clients.claim())))
const mine = (u) => u.startsWith(registration.scope) && !u.startsWith(`${registration.scope}app/`) && !u.endsWith('.apk')
self.addEventListener('message', (e) => e.waitUntil(caches.open(NAME).then((c) => Promise.allSettled(e.data.filter(mine).map((u) => c.add(u))))))
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || !mine(e.request.url)) return
  const keep = (r) => { if (r.ok) { const copy = r.clone(); e.waitUntil(caches.open(NAME).then((c) => c.put(e.request, copy))) } return r }
  e.respondWith(e.request.mode === 'navigate'
    ? fetch(e.request).then(keep).catch(async () => (await caches.match(e.request, { ignoreSearch: true })) ?? (await caches.match(registration.scope)) ?? Response.error())
    : caches.match(e.request).then((hit) => hit ?? fetch(e.request).then(keep)))
})
