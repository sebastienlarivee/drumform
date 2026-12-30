// Reuse Studio's knob scales, time ordering, per-bank locks and preset format.
import { randomBytes, randomInt } from 'node:crypto'
import { specification, changeControl } from '../src/drumform/studio/web/controls.js'
import { readLocks, editPrompt, nextSettings, soundKeys, fineKeys } from '../src/drumform/studio/web/locks.js'
import { modelKit } from '../src/drumform/studio/web/files.js'
import { recipe, withLocks, wavBytes } from '../src/drumform/studio/web/audio.js'

const seed = () => randomInt(0, 2 ** 31)
const times = ['attack', 'body', 'decay']

export function locksFor(before, options) {
  const list = (given, prior, all) => (given === 'all' ? [...all] : (given ?? prior))
  return readLocks({
    sound: list(options.soundLocks, before.sound, soundKeys),
    fine: list(options.fineLocks, before.fine, fineKeys),
  })
}

function readings(hit) {
  const { settings: s, proposal: p } = hit
  return Object.fromEntries(soundKeys.map((k) => [k, Number(specification(k, false, s, p, s.width).text)]))
}

export function describe(clip, h) {
  const s = h.settings
  return {
    clip,
    instrument: s.instrument,
    prompt: s.prompt,
    seed: s.seed,
    styleSeed: s.styleSeed,
    kit: h.model.includes('+') ? h.model.split('+')[1] : null,
    strengthPct: s.amount * 100,
    promptKnobsPct: s.suggest * 100,
    tune: s.semitones,
    keepTiming: s.keep_envelope,
    sound: readings(h),
    units: 'attack, body, decay in ms. pitch in Hz. width in %. Other sound controls use -3 to +3.',
    targetHz: s.hz,
    detail: s.detail,
    tail: s.tail,
    timingPct: s.timing,
    toneDb: s.tone,
    pinned: !!s.pin,
    locks: h.locks,
    landmarksMs: h.marks?.times,
    limited: h.limited || [],
    digest: h.digest,
    studioTake: h.id,
    star: h.star,
  }
}

export class Vault {
  clips = new Map()
  keep(hit) {
    // Polling an unchanged editor should not evict the user's other clips.
    if (hit.id) {
      for (const [id, prior] of this.clips) {
        if (
          prior.id === hit.id &&
          prior.digest === hit.digest &&
          prior.model === hit.model &&
          prior.embed === hit.embed &&
          prior.star === hit.star &&
          JSON.stringify(prior.settings) === JSON.stringify(hit.settings) &&
          JSON.stringify(prior.locks) === JSON.stringify(hit.locks)
        ) {
          return describe(id, this.get(id))
        }
      }
    }
    const id = randomBytes(6).toString('hex')
    this.clips.set(id, hit)
    while (this.clips.size > 32) this.clips.delete(this.clips.keys().next().value)
    return describe(id, hit)
  }
  get(id) {
    const found = this.clips.get(id)
    if (!found) throw Error('This clip expired. Capture the take again or reopen a tagged WAV.')
    this.clips.delete(id)
    this.clips.set(id, found)
    return found
  }
}

export async function render(session, settings, kit, locks, embed = true) {
  const {
    audio,
    meta,
    model,
    digest,
    proposal,
    settings: result,
  } = await session.send('render', { settings, kit })
  const bytes = new Uint8Array(Buffer.from(audio, 'base64'))
  if (bytes.length > 5 * 1024 * 1024 || recipe(bytes).digest !== digest)
    throw Error('Unexpected Studio render.')
  return {
    model,
    settings: result,
    proposal,
    bytes,
    digest,
    marks: meta.landmarks,
    limited: meta.limited,
    locks: readLocks(locks, result),
    embed,
  }
}

export async function materialize(engine, h) {
  if (h.bytes) return h
  const session = await engine.session()
  const clone = await render(session, h.settings, modelKit(h.model, session.config), h.locks, h.embed)
  if (clone.digest !== h.digest)
    throw Error('This device rendered the recipe differently. Re-render a new clip before export.')
  h.bytes = clone.bytes
  return h
}

export function saveBytes(h, format) {
  if (format === 'json') {
    const preset = recipe(h.bytes)
    preset.studio = { locks: h.locks }
    return Buffer.from(JSON.stringify(preset, null, 2) + '\n')
  }
  return format === 'plain' || (format === 'wav' && h.embed === false)
    ? wavBytes(h.bytes, false)
    : withLocks(h.bytes, h.locks)
}

function applySound(s, proposal, params, locks, width) {
  if (!params) return
  // Set multiple time targets together. An old manual neighbor being
  // replaced in this edit must not constrain the other requested times.
  const copy = { ...s, knobs: { ...s.knobs }, frozen: s.frozen ? { ...s.frozen } : null }
  for (const t of times) {
    if (Object.hasOwn(params, t) && params[t] != null) {
      delete copy.knobs[t]
      if (copy.frozen) delete copy.frozen[t]
    } else if (
      Object.keys(params).some((k) => times.includes(k)) &&
      !copy.frozen &&
      locks.sound.includes(t)
    ) {
      copy.knobs[t] ??= proposal.inputs[t]
    }
  }
  for (const [k, input] of Object.entries(params)) {
    const spec = specification(k, false, s, proposal, width)
    if (k === 'pitch' && s.hz != null)
      throw Error('Use targetHz for this kick or set targetHz to null before editing pitch.')
    const val = input === null ? null : spec.fromDisplay(input)
    if (val !== null && (!Number.isFinite(val) || val < spec.min - 1e-6 || val > spec.max + 1e-6)) {
      const lo = spec.toDisplay(spec.min),
        hi = spec.toDisplay(spec.max)
      throw Error(
        k +
          ' is out of range for this sound. Use ' +
          lo.toFixed(2) +
          ' to ' +
          hi.toFixed(2) +
          ' ' +
          spec.unit +
          '.'
      )
    }
    changeControl(copy, proposal, k, false, val, width)
    if (times.includes(k) && val !== null && Math.abs(copy.knobs[k] - val) > 0.0001)
      throw Error('Keep Attack, Body and Decay in order. Set conflicting times together.')
  }
  s.knobs = copy.knobs
  s.width = copy.width
}

export async function shape(session, options, source) {
  const { config, send } = session
  const instrument = source?.settings.instrument ?? options.instrument
  const width = config.widths[instrument]
  const kit = options.kit === undefined ? (source ? modelKit(source.model, config) : null) : options.kit
  const base = options.seed === 'random' ? seed() : options.seed
  const locks = locksFor(source?.locks ?? readLocks(), options)
  let s
  if (source) {
    const scene = { ...source, locks }
    s =
      base != null && base !== source.settings.seed
        ? nextSettings(scene, base, width)
        : structuredClone(source.settings)
    if (base == null || base === source.settings.seed) {
      if (['prompt', 'strengthPct', 'promptKnobsPct'].some((k) => options[k] !== undefined))
        editPrompt(scene, s)
    }
  } else {
    s = {
      instrument,
      seed: base ?? seed(),
      prompt: options.prompt,
      suggest: config.start[instrument].suggest,
    }
  }
  if (options.strengthPct != null) s.amount = options.strengthPct / 100
  if (options.promptKnobsPct != null) s.suggest = options.promptKnobsPct / 100
  for (const [input, setting] of Object.entries({
    prompt: 'prompt',
    styleSeed: 'styleSeed',
    tune: 'semitones',
    keepTiming: 'keep_envelope',
    targetHz: 'hz',
    detail: 'detail',
    tail: 'tail',
  }))
    if (options[input] !== undefined) s[setting] = options[input]
  if (options.targetHz != null && s.knobs) delete s.knobs.pitch
  if (options.pin !== undefined) s.pin = options.pin ? source.marks : null
  if (options.sound || options.timingPct || options.toneDb) {
    const plan = await send('plan', { settings: s, kit })
    s = plan.settings
    applySound(s, plan.proposal, options.sound, locks, width)
    for (const changes of [options.timingPct, options.toneDb]) {
      for (const [k, v] of Object.entries(changes ?? {})) changeControl(s, plan.proposal, k, true, v, width)
    }
  }
  return render(session, s, kit, locks, source?.embed ?? true)
}

// Keep tool audio small and playable by PCM16-only MCP clients. Files retain
// the full 24-bit channels and the original length. No gain change or effects.
export function preview(h) {
  const wav = Buffer.from(wavBytes(h.bytes, false))
  let at = 12
  while (at + 8 <= wav.length && wav.toString('ascii', at, at + 4) !== 'data') {
    const len = wav.readUInt32LE(at + 4)
    at += 8 + len + (len % 2)
  }
  const channels = wav.readUInt16LE(22),
    rate = wav.readUInt32LE(24)
  if (at + 8 > wav.length || wav.readUInt16LE(34) !== 24 || ![1, 2].includes(channels) || rate !== 44100)
    throw Error('Expected a Drumform WAV.')
  const frames = Math.floor(wav.readUInt32LE(at + 4) / (3 * channels))
  const pcm = Buffer.alloc(44 + frames * 2)
  pcm.write('RIFF')
  pcm.writeUInt32LE(pcm.length - 8, 4)
  pcm.write('WAVEfmt ', 8)
  pcm.writeUInt32LE(16, 16)
  pcm.writeUInt16LE(1, 20)
  pcm.writeUInt16LE(1, 22)
  pcm.writeUInt32LE(rate, 24)
  pcm.writeUInt32LE(rate * 2, 28)
  pcm.writeUInt16LE(2, 32)
  pcm.writeUInt16LE(16, 34)
  pcm.write('data', 36)
  pcm.writeUInt32LE(frames * 2, 40)
  for (let i = 0, pos = at + 8; i < frames; i++, pos += 3 * channels) {
    const l = wav.readIntLE(pos, 3)
    const mono = channels === 1 ? l : (l + wav.readIntLE(pos + 3, 3)) / 2
    pcm.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(mono / 256))), 44 + 2 * i)
  }
  return { type: 'audio', mimeType: 'audio/wav', data: pcm.toString('base64') }
}
