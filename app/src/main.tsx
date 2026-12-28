import '@fontsource-variable/anek-latin/wdth.css'
import '@fontsource-variable/anek-devanagari/wdth.css'
import '@fontsource-variable/anek-telugu/wdth.css'
import '@fontsource-variable/anek-tamil/wdth.css'
import '@fontsource-variable/anek-kannada/wdth.css'
import './app.css'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { paint } from './theme'
import { native, onAndroidBack } from './lib/platform'

paint()
createRoot(document.getElementById('root')!).render(<App />)
onAndroidBack()
if (!native && import.meta.env.PROD && 'serviceWorker' in navigator)
  import('virtual:pwa-register').then((m) => m.registerSW({ immediate: true }))
