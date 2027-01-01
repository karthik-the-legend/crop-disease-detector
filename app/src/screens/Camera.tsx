import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { Camera as Cam, Flashlight, Images, Volume2, VolumeX, X } from 'lucide-react'
import { quality, type QualityIssue } from '../decide'
import { useT } from '../i18n'
import { leafShare } from '../lib/framing'
import { hush, speak } from '../lib/platform'
import { Checks } from '../ui'

type Caps = { torch?: boolean; zoom?: { min: number; max: number } }
interface P { crop: string; got: (b: ImageBitmap, zoom: number) => void; gallery: () => void; phone: () => void; close: () => void }

export const voiceOn = () => localStorage.getItem('guideVoice') === '1'

/** The camera with a frame for one leaf. The words under the frame come from the same photo test the check uses, on the picture now in view. */
export function Camera({ crop, got, gallery, phone, close }: P) {
  const L = useT(), video = useRef<HTMLVideoElement>(null), frame = useRef<HTMLDivElement>(null), track = useRef<MediaStreamTrack | null>(null)
  const [state, setState] = useState<'wait' | 'on' | 'no'>('wait'), [see, setSee] = useState<QualityIssue | 'far' | 'good' | null>(null)
  const [voice, setVoice] = useState(voiceOn), [mute, setMute] = useState(false)
  const [caps, setCaps] = useState<Caps>({}), [light, setLight] = useState(false), [zoom, setZoom] = useState(1)

  useEffect(() => {
    let gone = false, stream: MediaStream | null = null, turn = 0, again = 0
    const end = (s: MediaStream | null) => s?.getTracks().forEach((t) => t.stop())
    const stop = () => { turn++; clearTimeout(again); end(stream); stream = null; track.current = null }
    // A camera that is busy for a moment is asked again; one that is refused or missing is not.
    const start = async (left = 2) => {
      const me = ++turn, old = () => gone || me !== turn; let s: MediaStream | null = null; setState('wait')
      try {
        s = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } } })
        if (old()) return end(s)
        stream = s; track.current = s.getVideoTracks()[0]; setCaps((track.current.getCapabilities?.() ?? {}) as Caps)
        video.current!.srcObject = s; await video.current!.play(); if (!old()) setState('on')
      } catch (e) {
        end(s); if (old()) return
        stream = null; track.current = null
        if (left && !['NotAllowedError', 'NotFoundError', 'SecurityError', 'TypeError'].includes((e as Error).name)) again = window.setTimeout(() => start(left - 1), 700)
        else setState('no')
      }
    }
    const seen = () => { if (document.hidden) { stop(); setLight(false) } else if (!stream) start() }
    start(); document.addEventListener('visibilitychange', seen)
    return () => { gone = true; document.removeEventListener('visibilitychange', seen); stop() }
  }, [])

  /** How much of the picture's short side the frame covers on screen. */
  const share = () => {
    const v = video.current!, k = Math.max(v.clientWidth / v.videoWidth, v.clientHeight / v.videoHeight)
    return Math.min(1, frame.current!.clientWidth / k / Math.min(v.videoWidth, v.videoHeight))
  }
  useEffect(() => {
    if (state !== 'on') return
    const c = document.createElement('canvas'); c.width = c.height = 256
    const x = c.getContext('2d', { willReadFrequently: true })!
    // Shrunk first where the video is, so the phone copies a small picture and not a whole frame.
    const small = document.createElement('canvas'); small.width = small.height = 256; const y = small.getContext('2d')!
    const id = setInterval(() => {
      const v = video.current
      if (!v?.videoWidth) return
      const s = Math.min(v.videoWidth, v.videoHeight) * share()
      y.drawImage(v, (v.videoWidth - s) / 2, (v.videoHeight - s) / 2, s, s, 0, 0, 256, 256); x.drawImage(small, 0, 0)
      const px = x.getImageData(0, 0, 256, 256).data
      setSee(quality(px, 256) ?? (leafShare(px) < .2 ? 'far' : 'good'))
    }, 700)
    return () => clearInterval(id)
  }, [state])

  const words = L.t(state === 'wait' ? 'loading' : !see || see === 'noPlant' ? 'camHint' : see === 'good' ? 'camGood' : see === 'far' ? 'camFar' : see)
  // Say it once it has stayed true for a moment, not at every flicker.
  useEffect(() => {
    if (!voice || state !== 'on') return
    const id = setTimeout(() => speak(words, L.bcp).then((ok) => setMute(!ok)), 1200)
    return () => clearTimeout(id)
  }, [voice, state, words, L.bcp])
  useEffect(() => hush, [])
  const set = (o: object) => track.current?.applyConstraints({ advanced: [o as MediaTrackConstraintSet] }).catch(() => undefined)
  const snap = async () => got(await createImageBitmap(video.current!), 1 / share())
  return (
    <section className="cam">
      <header className="bar"><button className="icon" onClick={close} aria-label={L.t('close')}><X aria-hidden /></button><h1>{L.crop(crop)}</h1>
        {state !== 'no' && <button className="say-it" aria-pressed={voice} onClick={() => { localStorage.setItem('guideVoice', voice ? '0' : '1'); setVoice(!voice); setMute(false); hush() }}>{voice ? <Volume2 aria-hidden /> : <VolumeX aria-hidden />}{L.t('voiceHelp')}</button>}</header>
      {state === 'no'
        ? <div className="camless" role="alert"><p>{L.t('camNo')}</p><button className="go" onClick={phone}><Cam aria-hidden />{L.t('phoneCam')}</button><button className="alt" onClick={gallery}><Images aria-hidden />{L.t('gallery')}</button></div>
        : <><div className="view"><video ref={video} muted playsInline aria-label={L.t('camHint')} />
            <div className={`leafframe${see === 'good' ? ' fine' : ''}`} ref={frame} aria-hidden><i /><i /><i /><i />
              {see !== 'good' && <svg viewBox="0 0 100 100"><path d="M50 8C76 24 84 46 74 66 67 80 57 84 50 85 43 84 33 80 26 66 16 46 24 24 50 8ZM50 20V95M50 40 65 30M50 40 35 30M50 56 69 46M50 56 31 46M50 71 66 62M50 71 34 62" /></svg>}</div></div>
          <div className="panel">
            <Checks see={see} /><p className="hint" role="status">{words}</p>{mute && <p className="note" role="status">{L.t('noVoice')}</p>}
            {caps.zoom && caps.zoom.max > caps.zoom.min && <label className="zoom"><span>{L.t('zoom')}</span><input type="range" min={Math.max(1, caps.zoom.min)} max={Math.min(5, caps.zoom.max)} step=".1" value={zoom} style={{ '--p': `${(zoom - 1) * 25}%` } as CSSProperties} onChange={(e) => { setZoom(+e.target.value); set({ zoom: +e.target.value }) }} /></label>}
            <div className="shutter"><button onClick={gallery}><Images aria-hidden />{L.t('gallery')}</button>
              <button className="snap" disabled={state !== 'on'} onClick={snap} aria-label={L.t('takePhoto')} />
              {caps.torch ? <button aria-pressed={light} onClick={() => { setLight(!light); set({ torch: !light }) }}><Flashlight aria-hidden />{L.t('torch')}</button>
                : <button onClick={phone}><Cam aria-hidden />{L.t('phoneCam')}</button>}</div></div></>}
    </section>
  )
}
