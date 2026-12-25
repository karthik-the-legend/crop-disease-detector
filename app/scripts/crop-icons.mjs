// Writes public/crops/*.svg: crop pictures from Microsoft's Fluent Emoji (MIT), plus cotton and squash, which it lacks.
import { readFileSync, writeFileSync } from 'node:fs'
const { icons } = JSON.parse(readFileSync(new URL('../node_modules/@iconify-json/fluent-emoji-flat/icons.json', import.meta.url)))
const MAP = { Rice: 'sheaf-of-rice', Tomato: 'tomato', Potato: 'potato', Cornmaize: 'ear-of-corn', Pepperbell: 'bell-pepper', Grape: 'grapes', Orange: 'tangerine', Apple: 'red-apple', Peach: 'peach', Cherryincludingsour: 'cherries', Strawberry: 'strawberry' }
const OWN = {
  Cotton: '<path fill="#8b5a2b" d="M15 20h2v10h-2z"/><path fill="#a86b38" d="M6 17c1 6 5 9 10 9s9-3 10-9l-5 3-5-2-5 2z"/><g fill="#fff" stroke="#c9ced6"><circle cx="10" cy="14" r="6"/><circle cx="22" cy="14" r="6"/><circle cx="16" cy="9" r="6.5"/><circle cx="16" cy="17" r="5.5"/></g>',
  Squash: '<path fill="#5d7f2a" d="M14 3h4l1 6h-6z"/><ellipse cx="9" cy="19" rx="7" ry="9.5" fill="#f28a1d"/><ellipse cx="23" cy="19" rx="7" ry="9.5" fill="#f28a1d"/><ellipse cx="16" cy="19" rx="7" ry="10.5" fill="#ffa63d"/>',
}
for (const [k, body] of [...Object.entries(MAP).map(([k, n]) => [k, icons[n].body]), ...Object.entries(OWN)])
  writeFileSync(new URL(`../public/crops/${k}.svg`, import.meta.url), `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">${body}</svg>\n`)
