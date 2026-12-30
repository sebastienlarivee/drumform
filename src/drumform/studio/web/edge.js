// Use a uniform, ordered pixel field in CSS pixels, even on HiDPI displays.
// Draw once per sound and size so moving a timing goal only repaints the overlay.
const bayer = [
  0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20,
  62, 30, 54, 22, 3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25, 15, 47, 7, 39, 13, 45, 5, 37,
  63, 31, 55, 23, 61, 29, 53, 21,
]
const blur = (data, r) => {
  let total = 0
  const n = data.length,
    out = new Float32Array(n)
  for (let i = -r; i < n; i++) {
    if (i > r) total -= data[i - r - 1]
    if (i + r < n) total += data[i + r]
    if (i >= 0) out[i] = total / (Math.min(i + r, n - 1) - Math.max(0, i - r) + 1)
  }
  return out
}
const smooth = (data, r) => blur(blur(data, r), r)
// Use both channels so out-of-phase stereo hits remain visible. Local
// high-frequency energy changes the pixel hue very slightly.
function measurements(s, w) {
  const top = new Float32Array(w),
    bottom = new Float32Array(w),
    bright = new Float32Array(w)
  let peak = 0
  for (let x = 0; x < w; x++) {
    let low = 0,
      high = 0,
      sum = 0,
      rate = 0
    const a = Math.floor((x * s.frames) / w),
      b = Math.max(a + 1, Math.floor(((x + 1) * s.frames) / w))
    for (const ch of s.channels)
      for (let i = a; i < b; i++) {
        const v = ch[i]
        low = Math.min(low, v)
        high = Math.max(high, v)
        const diff = i ? v - ch[i - 1] : 0
        rate += diff * diff
        sum += v * v
      }
    peak = Math.max(peak, -low, high)
    top[x] = high
    bottom[x] = -low
    bright[x] = Math.min(1, Math.sqrt(rate / (sum + 0.000001)) * 0.8)
  }
  return { top, bottom, peak: Math.max(0.1, peak), bright: smooth(bright, 3) }
}
const clamp = (v) => Math.max(0, Math.min(1, v))
export function waveRaster(s, width, span, scale) {
  const ctx = document.createElement('canvas').getContext('2d')
  const px = 1.36
  const w = Math.max(1, Math.round(width / scale / px)),
    h = Math.max(3, Math.round(span / scale / px) | 1)
  ctx.canvas.width = w
  ctx.canvas.height = h
  const bits = ctx.createImageData(w, h),
    data = bits.data
  const { top, bottom, peak, bright } = measurements(s, w)
  const gain = 0.84 / peak,
    mid = (h - 1) / 2
  const table = [
    [11, 33, 65, 0],
    [28, 70, 118, 132],
    [41, 89, 160, 161],
    [69, 132, 200, 213],
    [91, 158, 223, 255],
    [137, 194, 241, 255],
    [186, 223, 252, 255],
    [226, 243, 255, 255],
  ]
  const polarity = [top, bottom]
  for (let x = 0; x < w; x++) {
    const air = bright[x]
    for (let y = 0; y < h; y++) {
      const at = (x + y * w) * 4,
        d = y - mid,
        sign = d < 0 ? 0 : 1,
        v = Math.abs(d)
      const amp = polarity[sign][x] * gain * mid
      const edge = v - amp
      const raw = clamp(0.45 - edge)
      const t = (bayer[(x % 8) + (y % 8) * 8] + 0.5) / 64

      // Limit the halo to the immediate neighbourhood of each peak.
      const radius = clamp(amp / 7) * 7 + 1.6
      const depth = clamp(-edge / (1.6 + Math.min(amp * 0.5, 7.2)))
      const halo = clamp(1 - Math.max(0, edge) / radius)
      const val =
        raw * (3.2 + depth * 2.2 + 1.2 * clamp(1 - v / mid)) + (1 - raw) * 1.71 * halo * halo * clamp(amp / 2)
      const id = Math.floor(val) + (val % 1 > t ? 1 : 0)
      if (!id) continue
      const p = table[Math.min(id, 7)]
      data[at] = p[0] + air * Math.max(0, id - 1) * 5
      data[at + 1] = p[1] - air * id * 1.4
      data[at + 2] = p[2] + air * id * 3
      data[at + 3] = p[3]
    }
  }
  ctx.putImageData(bits, 0, 0)
  return ctx.canvas
}

export function ruler(c, s, width, height, scale) {
  const dur = s.duration
  const step =
    [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10].find(
      (q) => q * Math.max(3, width / (100 * scale)) >= dur
    ) || 10
  c.font = 10 * scale + 'px "IBM Plex Mono",Consolas,monospace'
  for (let i = 0; (i * step) / 5 < dur; i++) {
    const x = Math.round(((s.origin / s.buffer.sampleRate + (i * step) / 5) / dur) * width)
    c.fillStyle = i % 5 ? '#add3f238' : '#cdebff80'
    c.fillRect(x, height - scale * (i % 5 ? 6 : 11), Math.max(1, scale * 0.8), scale * (i % 5 ? 3 : 8))
    if (i % 5 || x + 55 * scale >= width) continue
    c.fillStyle = '#95b1cb'
    c.fillText(
      dur >= 1 ? Number(((i * step) / 5).toFixed(3)) + ' s' : Math.round(i * step * 200) + ' ms',
      x + scale * 6,
      height - 3 * scale
    )
  }
}
