// "Can I spray today?" Forecast: open-meteo.com (CC BY 4.0). Only a position rounded to about 10 km is sent.
export interface Now { rain: number; wind: number; heat: number }
export interface Hourly { time: string[]; precipitation: number[]; precipitation_probability: (number | null)[]; wind_speed_10m: number[] }
export type Why = 'good' | 'rain' | 'wind' | 'hot'
export interface Hour { day: 0 | 1; hour: number; why: Why }
export interface Place { name: string; lat: number; lon: number }

/**
 * Daylight hours of today and tomorrow, from now on. The series starts at 00:00 today.
 * Wind limit: ICAR's Indian Farming gives 3 m/s (10.8 km/h) for spraying; 11 am to 3 pm is the usual hot window.
 * Rain: 4 dry hours is a cautious general rule; the screen says the product label comes first.
 */
export function hours(h: Hourly, now: string): Hour[] {
  const wet = h.time.map((_, i) => h.precipitation[i] >= 0.2 || (h.precipitation_probability[i] ?? 0) >= 40)
  const today = now.slice(0, 10)
  return h.time.flatMap((t, i): Hour[] => {
    const hour = +t.slice(11, 13)
    if (i >= 48 || hour < 6 || hour > 17 || t.slice(0, 13) < now.slice(0, 13)) return []
    const why: Why = wet.slice(i, i + 5).some(Boolean) ? 'rain' : h.wind_speed_10m[i] >= 10 ? 'wind' : hour >= 11 && hour < 15 ? 'hot' : 'good'
    return [{ day: t.slice(0, 10) === today ? 0 : 1, hour, why }]
  })
}

/** Join neighbouring hours with the same answer: 6 to 9 good, 9 to 11 windy, ... */
export function spans(list: Hour[]) {
  const out: { day: 0 | 1; from: number; to: number; why: Why }[] = []
  for (const x of list) {
    const l = out.at(-1)
    if (l && l.day === x.day && l.why === x.why && l.to === x.hour) l.to++
    else out.push({ day: x.day, from: x.hour, to: x.hour + 1, why: x.why })
  }
  return out
}

const json = async (u: string) => {
  const r = await fetch(u, { signal: AbortSignal.timeout(20_000) })
  if (!r.ok) throw new Error(String(r.status))
  return r.json()
}
export async function forecast(p: Place) {
  const d = await json(`https://api.open-meteo.com/v1/forecast?latitude=${p.lat.toFixed(1)}&longitude=${p.lon.toFixed(1)}&hourly=precipitation,precipitation_probability,wind_speed_10m&current=wind_speed_10m,temperature_2m&forecast_days=3&timezone=auto`)
  // `current.time` is the local time at the farm, whatever the phone's clock is set to.
  const list = hours(d.hourly, d.current.time), i = d.hourly.time.findIndex((t: string) => t.slice(0, 13) === d.current.time.slice(0, 13))
  const at: Now = { rain: d.hourly.precipitation_probability[i] ?? 0, wind: Math.round(d.current.wind_speed_10m), heat: Math.round(d.current.temperature_2m) }
  return { now: +d.current.time.slice(11, 13), at, list, spans: spans(list) }
}
export async function findTown(name: string, lang: string): Promise<Place | null> {
  const d = await json(`https://geocoding-api.open-meteo.com/v1/search?${new URLSearchParams({ name, language: lang, count: '1', countryCode: 'IN' })}`)
  const r = d.results?.[0]
  return r ? { name: [r.name, r.admin1].filter(Boolean).join(', '), lat: r.latitude, lon: r.longitude } : null
}
export const savedPlace = (): Place | null => JSON.parse(localStorage.getItem('place') ?? 'null')
export const locate = () => new Promise<Place>((ok, no) => navigator.geolocation.getCurrentPosition(
  (p) => ok({ name: '', lat: p.coords.latitude, lon: p.coords.longitude }), no, { timeout: 15_000, maximumAge: 3_600_000 }))
