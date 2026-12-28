// One living cotton plant, drawn from real leaf photos. It moves between screens to wherever an element says data-plant.
//   data-droop="0..1"   how far the leaves hang    data-sky="rain|wind"   what the weather does to it
interface Pose { x: number; y: number; s: number; o: number }
interface Branch { h: number; a: number; l: number; z: number; i: number; s: number; q: number; f?: 1 }
// h: height on the stem, a: angle of the leaf stalk, l: its length, z: leaf size, i: which leaf, s: shade, q: foreshortening, f: mirrored
const BRANCHES: Branch[] = [
  { h: .34, a: -78, l: 84, z: 122, i: 1, s: 2, q: .72 }, { h: .38, a: 74, l: 88, z: 124, i: 0, s: 2, q: .7, f: 1 }, { h: .86, a: 14, l: 52, z: 112, i: 3, s: 1, q: .86 },
  { h: .62, a: -52, l: 92, z: 138, i: 0, s: 1, q: .84 }, { h: .66, a: 55, l: 88, z: 136, i: 1, s: 1, q: .82 }, { h: .2, a: -58, l: 62, z: 112, i: 2, s: 0, q: .72 },
  { h: .24, a: 60, l: 66, z: 116, i: 1, s: 0, q: .74, f: 1 }, { h: .97, a: -22, l: 44, z: 122, i: 1, s: 0, q: .95 }, { h: .8, a: 38, l: 50, z: 96, i: 3, s: 0, q: .9, f: 1 }, { h: .5, a: -16, l: 40, z: 98, i: 0, s: 0, q: .82 },
]
const MOVE = 720, SOIL = ['#6b7c35', '#7f9440', '#566a2a', '#5a4430']
const calm = matchMedia('(prefers-reduced-motion: reduce)')
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v))
const out = (t: number) => 1 - (1 - t) ** 4
const dark = () => document.documentElement.dataset.theme === 'dark'

let leaves: HTMLCanvasElement[][] = [], loading = false
let canvas: HTMLCanvasElement | null = null, g: CanvasRenderingContext2D
let raf = 0, last = 0, slow = 0, W = 0, H = 0, D = 1
let spot: HTMLElement | null = null, from: Pose | null = null, since = 0, droop = 0
const now: Pose = { x: 0, y: 0, s: 1, o: 0 }
const drops: { x: number; y: number; v: number; l: number }[] = []

async function load() {
  loading = true
  leaves = await Promise.all([0, 1, 2, 3].map(async (n) => {
    const im = new Image(); im.src = `./plant/${n}.webp`; await im.decode()
    return [0, .18, .34].map((a) => {
      const c = document.createElement('canvas'); c.width = c.height = 320
      const x = c.getContext('2d')!
      x.drawImage(im, 0, 0, 320, 320); x.globalCompositeOperation = 'source-atop'; x.fillStyle = `rgba(4,30,16,${a})`; x.fillRect(0, 0, 320, 320)
      return c
    })
  }))
}

/** Where the plant should stand, in page coordinates: it then scrolls with the page by itself. */
function target(): Pose {
  if (!spot) return { ...now, s: now.s * .96, o: 0 }
  let x = 0, y = 0
  for (let n: HTMLElement | null = spot; n; n = n.offsetParent as HTMLElement | null) { x += n.offsetLeft; y += n.offsetTop }
  return { x: x + spot.offsetWidth / 2, y: y + spot.offsetHeight, s: Math.min(spot.offsetHeight / 372, spot.offsetWidth / 300), o: 1 }
}

function draw(t: number, sky: string) {
  const { x, y, s, o } = now, d = droop, still = calm.matches || slow > 24, night = dark()
  g.save(); g.globalAlpha = o; g.translate(x, y); g.scale(s, s)
  let f = g.createRadialGradient(0, 2, 4, 0, 2, 120)
  f.addColorStop(0, night ? '#0009' : '#20402044'); f.addColorStop(1, '#0000')
  g.save(); g.scale(1, .16); g.fillStyle = f; g.beginPath(); g.arc(0, 0, 125, 0, 7); g.fill(); g.restore()
  g.fillStyle = '#d9d3c4'; g.beginPath(); g.ellipse(0, -84, 88, 17, 0, 0, 7); g.fill()
  g.fillStyle = '#4a3524'; g.beginPath(); g.ellipse(0, -82, 80, 13, 0, 0, 7); g.fill()
  for (let k = 0; k < 90; k++) { const a = k * 2.4, r = Math.sqrt(k / 90); g.fillStyle = SOIL[k % 4]; g.beginPath(); g.ellipse(Math.cos(a) * r * 74, -83 + Math.sin(a) * r * 10, 5.5, 2.8, 0, 0, 7); g.fill() }

  const tall = 218 * (1 - d * .07), gust = sky === 'wind' ? 1 : 0
  const sway = (k: number, m = 1) => still ? 0 : Math.sin(t * 1.1 * m + k) * 1.5 + gust * (Math.sin(t * 5 + k * 1.3) * 7 + 10)
  const lean = sway(0) * .25 + d * 3
  const stem = (h: number): [number, number] => [Math.sin(lean * h * h * .05) * tall * h * .6 + Math.sin(h * 5) * 3, -84 - tall * h]
  g.lineCap = 'round'; g.strokeStyle = '#6d7d3c'
  for (let k = 0; k < 12; k++) { g.lineWidth = 7 - k * .36; g.beginPath(); g.moveTo(...stem(k / 12)); g.lineTo(...stem((k + 1) / 12)); g.stroke() }
  BRANCHES.forEach((b, k) => {
    const [bx, by] = stem(b.h), side = Math.sign(b.a), dd = d * (.75 + .25 * Math.sin(k * 2.1))
    const a = (b.a + side * dd * 46 + sway(k, .9)) * Math.PI / 180, ex = bx + Math.sin(a) * b.l, ey = by - Math.cos(a) * b.l + dd * 16
    g.strokeStyle = b.s ? '#5d7234' : '#87994a'; g.lineWidth = 3.2
    g.beginPath(); g.moveTo(bx, by); g.quadraticCurveTo(bx + Math.sin(a * .55) * b.l * .55, by - Math.cos(a * .55) * b.l * .62, ex, ey); g.stroke()
    const z = b.z * 1.5
    g.save(); g.translate(ex, ey); g.rotate((b.a * .8 + side * dd * 82 + sway(k + 1, 1.2) * 1.3) * Math.PI / 180)
    g.scale((b.f ? -1 : 1) * (1 - dd * .3), b.q * (1 - dd * .22)); g.drawImage(leaves[b.i][b.s], -z / 2, -z * .75, z, z); g.restore()
  })

  f = g.createLinearGradient(-92, 0, 92, 0)
  f.addColorStop(0, '#e4ddcf'); f.addColorStop(.28, '#fffdf6'); f.addColorStop(.62, '#f3eee1'); f.addColorStop(1, '#b9b09c'); g.fillStyle = f
  g.beginPath(); g.moveTo(-90, -84); g.bezierCurveTo(-90, -68, 90, -68, 90, -84); g.bezierCurveTo(108, -40, 70, 0, 40, 1); g.lineTo(-40, 1); g.bezierCurveTo(-70, 0, -108, -40, -90, -84); g.closePath(); g.fill(); g.clip()
  g.strokeStyle = '#a99f8a30'; g.lineWidth = 1.5
  for (let k = 0; k < 9; k++) { g.beginPath(); g.ellipse(0, -78 + k * 9, 100, 13, 0, 0, Math.PI); g.stroke() }
  f = g.createLinearGradient(0, -60, 0, 4); f.addColorStop(0, '#fff0'); f.addColorStop(1, '#6a5c4055'); g.fillStyle = f; g.fillRect(-110, -90, 220, 95)
  g.restore()
}

function rain(dt: number, on: boolean) {
  if (on && drops.length < 80 && !calm.matches) for (let k = 0; k < 3; k++) drops.push({ x: now.x + (Math.random() - .5) * 260 * now.s, y: -20 - Math.random() * 60, v: 430 + Math.random() * 260, l: 4 + Math.random() * 5 })
  const end = now.y - now.s * 120
  g.strokeStyle = dark() ? '#e6f6ff' : '#3f86b3'; g.lineCap = 'round'; g.lineWidth = 3.2
  for (let k = drops.length; k--;) {
    const o = drops[k]; o.v += 700 * dt; o.y += o.v * dt
    if (o.y > end) { drops.splice(k, 1); continue }
    g.globalAlpha = .9 * clamp((end - o.y) / 70 + .2); g.beginPath(); g.moveTo(o.x, o.y); g.lineTo(o.x, o.y + o.l); g.stroke()
  }
  g.globalAlpha = 1
}

function fit() {
  if (!canvas) return
  W = document.documentElement.clientWidth; H = innerHeight; D = Math.min(2, devicePixelRatio || 1)
  if (canvas.width !== Math.round(W * D) || canvas.height !== Math.round(H * D)) { canvas.width = Math.round(W * D); canvas.height = Math.round(H * D) }
}

function frame(ms: number) {
  raf = 0
  if (!canvas) return
  const moving = !!from, gap = ms - last
  // Once settled, 30 pictures a second are enough and spare the battery.
  if (!moving && gap < 30) { raf = requestAnimationFrame(frame); return }
  const dt = Math.min(.06, gap / 1000); last = ms
  const el = document.querySelector<HTMLElement>('[data-plant]')
  if (el !== spot) { spot = el; from = { ...now }; since = ms; if (now.o < .02 && el) from = { ...target(), o: 0 } }
  const goal = target(), e = from ? clamp((ms - since) / (calm.matches ? 1 : MOVE)) : 1
  if (from) {
    const q = out(e)
    now.x = from.x + (goal.x - from.x) * q; now.y = from.y + (goal.y - from.y) * q; now.s = from.s + (goal.s - from.s) * q
    now.o = from.o + (goal.o - from.o) * out(clamp(e * (goal.o ? 1.6 : 2.6)))
    if (e >= 1) from = null
  } else Object.assign(now, goal)
  const want = +(spot?.dataset.droop ?? 0), sky = spot?.dataset.sky ?? ''
  droop = calm.matches ? want : droop + (want - droop) * Math.min(1, dt * 4.2)
  const seen = scrollY < now.y && !document.hidden
  if (seen || moving) {
    const t0 = performance.now()
    g.setTransform(D, 0, 0, D, 0, 0); g.clearRect(0, 0, W, H)
    if (now.o > .01) draw(ms / 1000, sky)
    if (sky === 'rain' || drops.length) rain(dt, sky === 'rain')
    // A phone that cannot keep up gets a still plant instead of a jerky one.
    if (performance.now() - t0 > 22) slow++; else if (slow <= 24) slow = Math.max(0, slow - .2)
  }
  const idle = !from && (!spot || ((calm.matches || slow > 24) && !sky && Math.abs(want - droop) < .01))
  if (!idle) raf = requestAnimationFrame(frame)
}

/** Call after a screen changes. Costs nothing while no screen shows the plant. */
export function wake() {
  if (raf || !canvas) return
  if (!leaves.length) { if (!loading) load().then(wake, () => { loading = false }); return }
  if (!now.o && !document.querySelector('[data-plant]')) return
  last = performance.now() - 40; raf = requestAnimationFrame(frame)
}
export function mount(c: HTMLCanvasElement | null) {
  canvas = c
  if (!c) { cancelAnimationFrame(raf); raf = 0; return }
  g = c.getContext('2d')!; fit(); wake()
}
/** Middle of the plant on screen, for the circle that opens when the colours change. */
export const heart = () => spot && now.o > .5 ? { x: now.x, y: now.y - now.s * 190 - scrollY } : null
addEventListener('resize', () => { fit(); wake() })
document.addEventListener('visibilitychange', wake)
