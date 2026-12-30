import { traceLevel } from './envelope.js'

// Read the PCM we generate directly. A user's dropped file only takes the preset path.
export function unpack(value) {
  const raw = atob(value)
  const bytes = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
  return bytes
}

export function encode(bytes) {
  return btoa(String.fromCharCode(...bytes))
}

function chunks(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const name = (i) => String.fromCharCode(...bytes.subarray(i, i + 4))
  if (bytes.length < 12 || name(0) !== 'RIFF' || name(8) !== 'WAVE')
    throw Error('Choose a Drumform WAV or a preset JSON.')
  const end = view.getUint32(4, true) + 8
  if (end < 12 || end > bytes.length) throw Error('Incomplete WAV file.')
  const parts = new Map()
  let pos = 12
  for (let i = 0; pos + 8 <= end && i < 256; i++) {
    const key = name(pos)
    const length = view.getUint32(pos + 4, true)
    const start = pos + 8
    pos = start + length + (length % 2)
    if (pos > end) throw Error('Incomplete WAV chunk.')
    if (!parts.has(key)) parts.set(key, { start, length })
  }
  return parts
}

export function wavBytes(bytes, embed) {
  if (embed) return bytes
  const part = chunks(bytes).get('DFRM')
  if (!part) return bytes
  // The encoder always puts our metadata last. Avoid altering any other chunk.
  if (part.start + part.length + (part.length % 2) !== bytes.length)
    throw Error('Could not safely strip settings from this WAV.')
  const audio = bytes.slice(0, part.start - 8)
  new DataView(audio.buffer).setUint32(4, audio.length - 8, true)
  return audio
}

export function recipe(bytes, isJSON = false) {
  if (!isJSON) {
    const part = chunks(bytes).get('DFRM')
    if (!part)
      throw Error('No Drumform settings in this WAV. Try an original tagged export or a preset JSON.')
    bytes = bytes.subarray(part.start, part.start + part.length)
  }
  if (bytes.length > 65536) throw Error('This preset is too large.')
  try {
    const preset = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes))
    if (
      preset?.format === 1 &&
      typeof preset.model === 'string' &&
      preset.settings &&
      typeof preset.settings === 'object' &&
      !Array.isArray(preset.settings)
    )
      return preset
  } catch {
    /* Give a readable error even if the bytes are not text. */
  }
  throw Error('Expected a Drumform v1 preset.')
}

// A lock changes the next roll without changing today's audio. Rewrite only
// the final recipe chunk so saves and native drags can carry that choice.
export function withLocks(bytes, locks) {
  if (!locks) return bytes
  const preset = recipe(bytes)
  if (!preset.settings.frozen && !preset.studio?.locks && !locks.sound.length && !locks.fine.length)
    return bytes
  preset.studio = { ...preset.studio, locks }
  const payload = new TextEncoder().encode(JSON.stringify(preset))
  if (payload.length > 65536) throw Error('This preset is too large.')
  const raw = wavBytes(bytes, false)
  const dest = new Uint8Array(raw.length + 8 + payload.length + (payload.length % 2))
  dest.set(raw)
  const view = new DataView(dest.buffer)
  view.setUint32(4, dest.length - 8, true)
  dest.set([68, 70, 82, 77], raw.length) // DFRM
  view.setUint32(raw.length + 4, payload.length, true)
  dest.set(payload, raw.length + 8)
  return dest
}

export function decode(bytes, origin = 0) {
  const parts = chunks(bytes)
  const fmt = parts.get('fmt ')
  const data = parts.get('data')
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (
    !fmt ||
    fmt.length < 16 ||
    !data ||
    view.getUint16(fmt.start, true) !== 1 ||
    view.getUint16(fmt.start + 14, true) !== 24
  )
    throw Error('Expected a 24-bit PCM render.')
  const n = view.getUint16(fmt.start + 2, true)
  const rate = view.getUint32(fmt.start + 4, true)
  const length = data.length / (n * 3)
  if (rate !== 44100 || ![1, 2].includes(n) || !Number.isInteger(length) || length < 1 || length > 13 * rate)
    throw Error('Unexpected render length or sample rate.')
  const buffer = new AudioBuffer({ length, numberOfChannels: n, sampleRate: rate })
  const channels = Array.from({ length: n }, (_, i) => buffer.getChannelData(i))
  // Display the audible part with a small margin. The export still includes every frame.
  let last = 0
  for (let c = 0; c < n; c++) {
    const dest = channels[c]
    for (let i = 0, p = data.start + c * 3; i < length; i++, p += 3 * n) {
      const sample = ((bytes[p] << 8) | (bytes[p + 1] << 16) | (bytes[p + 2] << 24)) / 2147483648
      dest[i] = sample
      if (Math.abs(sample) > 0.002 && i > last) last = i
    }
  }
  const frames = Math.min(length, Math.max(Math.floor(0.14 * rate), Math.floor(last * 1.075 + 0.018 * rate)))
  return { buffer, channels, frames, origin, duration: frames / rate }
}

function envelope(sound, columns) {
  const result = new Float32Array(columns * 2)
  for (let i = 0; i < columns; i++) {
    const a = Math.floor((i * sound.frames) / columns)
    const b = Math.floor(((i + 1) * sound.frames) / columns)
    let low = 0,
      high = 0
    for (const channel of sound.channels) {
      for (let j = a; j < b; j++) {
        low = Math.min(low, channel[j])
        high = Math.max(high, channel[j])
      }
    }
    result[2 * i] = low
    result[2 * i + 1] = high
  }
  return result
}

export function thumbnail(sound) {
  return envelope(sound, 96)
}

function setup(canvas) {
  const scale = Math.min(window.devicePixelRatio || 1, 3)
  const width = Math.round(canvas.clientWidth * scale)
  const height = Math.round(canvas.clientHeight * scale)
  if (!width || !height) return null
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  return { ctx, width, height, scale }
}

function trace(ctx, peaks, width, height, color) {
  const n = peaks.length / 2
  const mid = Math.floor(height / 2)
  const factor = height * 0.49
  ctx.fillStyle = color
  for (let i = 0; i < n; i++) {
    const left = Math.floor((i * width) / n)
    const top = mid - Math.round(peaks[2 * i + 1] * factor)
    const bottom = mid - Math.round(peaks[2 * i] * factor)
    ctx.fillRect(left, top, Math.max(1, Math.ceil(((i + 1) * width) / n) - left), Math.max(1, bottom - top))
  }
}

export function drawThumbnail(canvas, peaks, current) {
  const box = setup(canvas)
  if (box)
    trace(
      box.ctx,
      peaks,
      box.width,
      box.height,
      getComputedStyle(canvas)
        .getPropertyValue(current ? '--blue' : '--sub')
        .trim()
    )
}

export class Scope {
  constructor(canvas, head) {
    this.canvas = canvas
    this.head = head
    this.resize = new ResizeObserver(() => this.draw())
    this.resize.observe(canvas)
  }
  overlayFor(overlay) {
    if (
      overlay?.name === this.overlay?.name &&
      overlay?.target === this.overlay?.target &&
      !!overlay === !!this.overlay
    )
      return
    this.overlay = overlay
    this.draw()
  }
  set(sound) {
    this.cache = null
    this.sound = sound
    this.draw()
  }
  draw() {
    const box = setup(this.canvas)
    if (!box || !this.sound) return
    const { ctx, width, height, scale } = box
    const styles = getComputedStyle(this.canvas)
    const paint = (key) => styles.getPropertyValue('--' + key).trim()
    const { duration } = this.sound
    const span = height - Math.round(15 * scale)
    const ticks = Math.max(3, Math.floor(width / (86 * scale)))
    const step =
      [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10].find((s) => s * ticks >= duration) || 10
    ctx.font = `${Math.round(11 * scale)}px "Segoe UI", sans-serif`
    for (let i = 0; i * step < duration; i++) {
      const x = Math.round(((this.sound.origin / this.sound.buffer.sampleRate + i * step) / duration) * width)
      if (i > 0) {
        ctx.fillStyle = paint('grid')
        ctx.fillRect(x, 0, 1, span)
      }
      if (x + 40 * scale < width) {
        ctx.fillStyle = paint('sub')
        const label = duration > 1 ? `${+(i * step).toFixed(3)} s` : `${Math.round(i * step * 1000)} ms`
        ctx.fillText(label, x + 5 * scale, height - 5 * scale)
      }
    }
    if (this.cache?.length !== width * 2) this.cache = envelope(this.sound, width)
    trace(ctx, this.cache, width, span, paint(this.overlay ? 'dim-wave' : 'wave-ink'))
    if (this.overlay) traceLevel(ctx, this.sound, { width, height: span, scale, paint }, this.overlay)
  }
  position(seconds) {
    this.head.hidden = !this.sound || seconds == null || seconds > this.sound.duration
    if (!this.head.hidden) this.head.style.left = (100 * seconds) / this.sound.duration + '%'
  }
}

// Keep the audition envelope independent of the rendered WAV and fade out an
// interrupted voice over a few milliseconds to avoid a discontinuity.
export class Player {
  constructor(scope) {
    this.scope = scope
    this.level = 0.65
  }
  unlock() {
    if (!this.context) {
      this.context = new AudioContext({ latencyHint: 'interactive' })
      this.gain = this.context.createGain()
      this.gain.gain.value = this.level
      this.gain.connect(this.context.destination)
    }
    if (this.context.state === 'suspended') this.context.resume().catch(() => {})
  }
  volume(level) {
    this.level = level
    if (this.gain) this.gain.gain.setTargetAtTime(level, this.context.currentTime, 0.004)
  }
  stop() {
    const prev = this.voice
    this.voice = null
    if (prev) {
      const t = this.context.currentTime
      prev.gain.gain.setValueAtTime(1, t)
      prev.gain.gain.linearRampToValueAtTime(0, t + 0.005)
      prev.source.stop(t + 0.006)
    }
    cancelAnimationFrame(this.frame)
    this.scope.position(null)
  }
  play(sound, offset = 0, track = true) {
    if (!sound) return
    this.unlock()
    this.stop()
    const ctx = this.context
    const source = ctx.createBufferSource()
    const gain = ctx.createGain()
    source.buffer = sound.buffer
    source.connect(gain).connect(this.gain)
    const start = ctx.currentTime
    const voice = (this.voice = { source, gain })
    if (offset) {
      gain.gain.setValueAtTime(0, start)
      gain.gain.linearRampToValueAtTime(1, start + 0.002)
    }
    source.onended = () => {
      source.disconnect()
      gain.disconnect()
      if (this.voice === voice) {
        this.voice = null
        this.scope.position(null)
      }
    }
    source.start(0, offset)
    const frame = () => {
      if (this.voice !== voice) return
      this.scope.position(offset + ctx.currentTime - start)
      this.frame = requestAnimationFrame(frame)
    }
    if (track) frame()
  }
}
