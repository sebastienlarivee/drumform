// These are percussion energy landmarks, not the breakpoints of a synth ADSR.
// Measure the entire final render, including both channels and transposition.
export const landmarks = ['attack', 'body', 'decay']
const fractions = [0.1, 0.5, 0.95]
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x))

export function analyze(sound) {
  const { channels, buffer } = sound
  const rate = buffer.sampleRate
  const bin = Math.max(1, Math.round(rate / 2000))
  const peaks = new Float32Array(Math.ceil(buffer.length / bin))
  const sum = new Float64Array(peaks.length)
  let total = 0
  for (let i = 0; i < buffer.length; i += bin) {
    let peak = 0
    const end = Math.min(i + bin, buffer.length)
    for (let f = i; f < end; f++) {
      for (let c = 0; c < channels.length; c++) {
        const v = channels[c][f]
        total += v * v
        peak = Math.max(peak, Math.abs(v))
      }
    }
    peaks[i / bin] = peak
    sum[i / bin] = total
  }
  // Find each crossing to the sample. The display smoothing never moves them.
  const marks = fractions.map((q) => {
    const goal = q * total
    let i = 0
    while (i + 1 < sum.length && sum[i] < goal) i++
    let energy = i ? sum[i - 1] : 0
    for (let f = i * bin; f < buffer.length; f++) {
      for (const channel of channels) energy += channel[f] ** 2
      if (energy >= goal) return f
    }
    return buffer.length - 1
  })
  // Short peak follower with a little look-ahead to show the leading slope.
  // Longer cymbal tails can tolerate a slower fall than very short hats.
  const fall = clamp(sound.duration * 0.105, 0.019, 0.165)
  const release = Math.exp(-bin / (rate * fall))
  const rise = Math.exp(-bin / (rate * 0.0015))
  for (let i = 1; i < peaks.length; i++) peaks[i] = Math.max(peaks[i], peaks[i - 1] * release)
  for (let i = peaks.length - 2; i >= 0; i--) peaks[i] = Math.max(peaks[i], peaks[i + 1] * rise)
  // A small zero-phase average keeps the visual trace legible at laptop size.
  const contour = new Float32Array(peaks.length)
  const radius = clamp(Math.round((sound.duration * rate) / (bin * 330)), 2, 28)
  let acc = 0
  for (let i = -radius; i < peaks.length; i++) {
    if (i + radius < peaks.length) acc += peaks[i + radius]
    if (i - radius - 1 >= 0) acc -= peaks[i - radius - 1]
    if (i >= 0) contour[i] = acc / (radius * 2 + 1)
  }
  return { marks, contour, bin }
}

export function targetSeconds(name, fine, state, proposal, hit) {
  if (!name || !proposal || !hit) return null
  const base = state.pin || hit.meta.landmarks
  const [mu, sd] = proposal.measures[name]
  const control = state.knobs[name] ?? state.frozen?.[name] ?? proposal.inputs[name]
  const ms = fine ? base.times[name] * (1 + (state.timing[name] || 0) / 100) : 2 ** (mu + sd * control)
  const speed = state.keep_envelope ? 1 : 2 ** (state.semitones / 12)
  return ms / (1000 * speed)
}

// Lay out short labels in reading order even when the landmarks cluster.
export function layout(xs, width, sizes) {
  const left = []
  for (let i = 0; i < xs.length; i++) {
    const limit = i === 0 ? 6 : left[i - 1] + sizes[i - 1] + 10
    left.push(Math.max(limit, xs[i] - sizes[i] / 2))
  }
  for (let i = xs.length - 1; i >= 0; i--) {
    const end = i === xs.length - 1 ? width - 6 : left[i + 1] - 10
    left[i] = Math.min(left[i], end - sizes[i])
  }
  return left
}

export function traceLevel(ctx, sound, box, overlay) {
  const { width, height, scale } = box
  const { marks, contour, bin } = (sound.energy ??= analyze(sound))
  const { frames, origin, buffer } = sound
  const w = width / scale,
    h = height / scale
  const mid = h / 2,
    amplitude = h * 0.49
  const at = (frame) => {
    const t = clamp(frame / bin - 0.5, 0, contour.length - 1)
    const from = Math.floor(t)
    const value = contour[from] + (t - from) * (contour[Math.ceil(t)] - contour[from])
    return mid - amplitude * value
  }
  const { paint } = box
  const curve = paint('warm')
  const marker = paint('landmark')
  ctx.save()
  ctx.scale(scale, scale)
  ctx.beginPath()
  ctx.moveTo(0, mid)
  for (let x = 0; x < w; x += 0.75) ctx.lineTo(x, at((x / w) * frames))
  ctx.lineJoin = 'round'
  ctx.lineWidth = 3.7
  ctx.strokeStyle = paint('wave')
  ctx.stroke()
  ctx.lineWidth = 1.9
  ctx.strokeStyle = curve
  ctx.stroke()
  const xs = marks.map((f) => clamp((f / frames) * w, 3, w - 3))
  const labels = marks.map((f, i) => {
    const ms = Math.max(0, ((f - origin) * 1000) / buffer.sampleRate)
    const value = ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms.toFixed(ms < 10 ? 1 : 0) + ' ms'
    return ['Attack', 'Body', 'Decay'][i] + '  ' + value
  })
  ctx.font = '600 11px Manrope, "Segoe UI", sans-serif'
  const sizes = labels.map((label) => ctx.measureText(label).width)
  const left = layout(xs, w, sizes)
  const line = h > 105 ? h - 9 : h - 6
  ctx.textBaseline = 'middle'
  for (let i = 0; i < marks.length; i++) {
    const x = xs[i],
      y = at(marks[i])
    const selected = overlay.name === landmarks[i]
    const labelX = left[i] + sizes[i] / 2
    // Snap only the vertical stroke to physical pixels. Timing, dots and
    // the label layout still follow the full-resolution energy crossings.
    const pixels = Math.max(1, Math.round((selected ? 1.8 : 1.2) * scale))
    const stem = (Math.round(x * scale - pixels / 2) + pixels / 2) / scale
    ctx.beginPath()
    ctx.moveTo(stem, y)
    ctx.lineTo(stem, Math.max(y, line - 15))
    ctx.lineTo(labelX, line - 8)
    // Keep the leader visible on pale peaks and dark tails alike.
    // The dashed edit target below keeps its own cool colour.
    ctx.strokeStyle = paint('wave')
    ctx.lineWidth = pixels / scale + 1.8
    ctx.globalAlpha = 0.78
    ctx.stroke()
    ctx.strokeStyle = marker
    ctx.lineWidth = pixels / scale
    ctx.globalAlpha = selected ? 1 : 0.84
    ctx.stroke()
    ctx.globalAlpha = 1
    ctx.beginPath()
    ctx.arc(x, y, selected ? 4.4 : 3.4, 0, 2 * Math.PI)
    ctx.fillStyle = marker
    ctx.fill()
    ctx.strokeStyle = paint('paper')
    ctx.lineWidth = 1.6
    ctx.stroke()
    ctx.fillStyle = paint('wave')
    ctx.fillRect(left[i] - 3, line - 7, sizes[i] + 6, 14)
    ctx.fillStyle = marker
    ctx.fillText(labels[i], left[i], line)
  }
  // The dotted cursor is only a requested goal. It changes during a drag,
  // even in manual mode while the solid trace still shows the last render.
  if (overlay.target != null) {
    const requested = ((overlay.target * buffer.sampleRate + origin) * w) / frames
    const x = clamp(requested, 1.5, w - 1.5)
    ctx.strokeStyle = paint('ink')
    ctx.setLineDash([3, 3])
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(x, 3)
    ctx.lineTo(x, line - 10)
    ctx.stroke()
    ctx.fillStyle = paint('ink')
    ctx.beginPath()
    ctx.moveTo(x - 4, 0)
    ctx.lineTo(x + 4, 0)
    ctx.lineTo(x, 6)
    ctx.fill()
    if (requested > w) {
      ctx.textAlign = 'right'
      ctx.fillText('Target ' + Math.round(overlay.target * 1000) + ' ms →', w - 9, 13)
    }
  }
  ctx.restore()
}
