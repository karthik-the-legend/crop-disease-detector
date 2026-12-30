/**
 * The part of a square picture that has a leaf colour, by the same colour rule as the photo test in decide.ts.
 * Only the live camera uses it, to suggest moving closer. It never refuses a photo and never reaches the model.
 */
export function leafShare(px: Uint8ClampedArray) {
  let k = 0
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i], g = px[i + 1], b = px[i + 2], max = Math.max(r, g, b), d = max - Math.min(r, g, b)
    if (max <= 30 || d / max <= 0.13) continue
    const h = max === r ? (((g - b) / d) * 60 + 360) % 360 : max === g ? ((b - r) / d) * 60 + 120 : ((r - g) / d) * 60 + 240
    if (h >= 25 && h <= 170) k++
  }
  return k * 4 / px.length
}
