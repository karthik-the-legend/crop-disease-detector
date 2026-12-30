import { App } from '@capacitor/app'
import { Capacitor } from '@capacitor/core'
import { Directory, Filesystem } from '@capacitor/filesystem'
import { Share } from '@capacitor/share'
import { TextToSpeech } from '@capacitor-community/text-to-speech'

export const native = Capacitor.isNativePlatform()

/** Chosen in Settings. */
const rate = () => localStorage.getItem('voice') === 'slow' ? 0.65 : 0.9

/** Speak text. Resolves true when finished, false when this device has no such voice. */
export async function speak(text: string, lang: string): Promise<boolean> {
  if (native) {
    try {
      if (!(await TextToSpeech.isLanguageSupported({ lang })).supported) return false
      await TextToSpeech.speak({ text, lang, rate: rate() })
      return true
    } catch { return false }
  }
  if (!('speechSynthesis' in window)) return false
  let voices = speechSynthesis.getVoices()
  if (!voices.length) {
    await new Promise((r) => { speechSynthesis.onvoiceschanged = r; setTimeout(r, 800) })
    voices = speechSynthesis.getVoices()
  }
  // A voice on the device first: it needs no internet and the words stay here.
  const own = voices.filter((v) => v.lang.startsWith(lang.slice(0, 2))).sort((a, b) => +!!b.localService - +!!a.localService || +b.lang.replace('_', '-').startsWith(lang) - +a.lang.replace('_', '-').startsWith(lang)), voice = own[0]
  if (!voice) return false
  speechSynthesis.cancel()
  return new Promise((r) => {
    const u = new SpeechSynthesisUtterance(text)
    u.voice = voice; u.lang = voice.lang; u.rate = rate()
    u.onend = () => r(true)
    u.onerror = (e) => r(e.error === 'interrupted' || e.error === 'canceled')
    speechSynthesis.speak(u)
  })
}
export const hush = () => { if (native) TextToSpeech.stop().catch(() => undefined); else window.speechSynthesis?.cancel() }

export async function share(title: string, text: string, jpeg: string) {
  try {
    if (native) {
      const f = await Filesystem.writeFile({ path: 'leaf-check.jpg', data: jpeg.split(',')[1], directory: Directory.Cache })
      await Share.share({ title, text, files: [f.uri] })
    } else {
      const file = new File([await (await fetch(jpeg)).blob()], 'leaf-check.jpg', { type: 'image/jpeg' })
      if (navigator.canShare?.({ files: [file] })) await navigator.share({ title, text, files: [file] })
      else if (navigator.share) await navigator.share({ title, text })
      else location.href = `https://wa.me/?text=${encodeURIComponent(`${title}\n${text}`)}`
    }
  } catch { /* closed the share sheet */ }
}

/** The copy made for sharing goes when checks are deleted. */
export const dropShared = () => { if (native) Filesystem.deleteFile({ path: 'leaf-check.jpg', directory: Directory.Cache }).catch(() => undefined) }

export function onAndroidBack() {
  if (native) App.addListener('backButton', () => { if (location.hash.length > 2) history.back(); else App.exitApp() })
}

// Optional online service (this repo's FastAPI backend). Everything else works without it.
export const API = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? ''
export interface Advice { status: string; treatment: string; sources: { source: string; page: number; organization?: string }[] }

export async function adviceAvailable(): Promise<boolean> {
  if (!navigator.onLine || (native && !API)) return false
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(90_000) })
    return r.ok && !!(await r.json()).advice
  } catch { return false }
}
export async function getAdvice(disease: string, lang: string): Promise<Advice> {
  const r = await fetch(`${API}/advice?${new URLSearchParams({ disease, lang_code: lang })}`, { signal: AbortSignal.timeout(90_000) })
  if (!r.ok) throw new Error(String(r.status))
  return r.json()
}
