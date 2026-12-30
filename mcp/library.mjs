import { open, mkdir, realpath, lstat, readdir } from 'node:fs/promises'
import { constants } from 'node:fs'
import { isAbsolute, relative, join, sep } from 'node:path'
import { recipe } from '../src/drumform/studio/web/audio.js'
import { modelKit } from '../src/drumform/studio/web/files.js'
import { render, saveBytes } from './sounds.mjs'

// Only two configured local roots. Imported bytes are parsed as a recipe,
// never used for synthesis. Never accept arbitrary output paths or replace files.
async function readPreset(root, file, onRead) {
  if (
    !root ||
    !file ||
    isAbsolute(file) ||
    file.includes('\\') ||
    file.includes(':') ||
    file.split('/').some((part) => !part || part.startsWith('.') || part.trim() !== part) ||
    !/\.(wav|json)$/i.test(file)
  )
    throw Error('Choose a relative tagged .wav or preset .json inside a configured folder.')
  const dir = await realpath(root)
  const path = await realpath(join(dir, file))
  const rel = relative(dir, path)
  if (isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep))
    throw Error('The file is outside the configured folder.')
  if (!(await lstat(path)).isFile()) throw Error('Choose a regular file.')
  const fd = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW || 0) | (constants.O_NONBLOCK || 0))
  let preset
  try {
    const stat = await fd.stat()
    const json = /\.json$/i.test(file)
    if (!stat.isFile() || stat.size > (json ? 65536 : 32 * 1024 * 1024))
      throw Error('Choose a smaller Drumform file.')
    onRead?.(stat.size)
    const bytes = Buffer.alloc(stat.size)
    // Reads on mounted and network drives can stop at a transport boundary.
    for (let off = 0; off < stat.size; ) {
      const { bytesRead } = await fd.read(bytes, off, stat.size - off, off)
      if (!bytesRead) throw Error('Could not read the whole recipe.')
      off += bytesRead
    }
    preset = recipe(new Uint8Array(bytes), json)
  } finally {
    await fd.close()
  }
  return preset
}

export async function loadSound(engine, root, file) {
  const preset = await readPreset(root, file)
  const session = await engine.session()
  const hit = await render(
    session,
    preset.settings,
    modelKit(preset.model, session.config),
    preset.studio?.locks
  )
  return { hit, match: preset.digest ? hit.digest === preset.digest : null }
}

// A bounded walk keeps a mistyped root from indexing an entire disk. Only
// return recognized recipes. Folder names, other files and errors stay local.
export async function findSounds(root, { query = '', offset = 0, limit = 12 } = {}) {
  if (!root) throw Error('No read-only collection is configured.')
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean)
  const results = []
  let examined = 0,
    visited = 0,
    bytes = 0,
    truncated = false,
    total = 0
  async function walk(dir, prefix, depth) {
    const entries = await readdir(dir, { withFileTypes: true })
    entries.sort((a, b) => a.name.localeCompare(b.name, 'en'))
    for (const entry of entries) {
      if (truncated || ++visited > 3000) {
        truncated = true
        break
      }
      if (entry.name.startsWith('.') || entry.isSymbolicLink()) continue
      const file = prefix + entry.name
      if (file.length > 480) continue
      if (entry.isDirectory()) {
        if (depth < 6) await walk(join(dir, entry.name), file + '/', depth + 1).catch(() => {})
        else truncated = true
        continue
      }
      if (!entry.isFile() || !/\.(wav|json)$/i.test(file)) continue
      if (++examined > 512 || bytes > 256 * 1024 * 1024) {
        truncated = true
        break
      }
      try {
        const preset = await readPreset(root, file, (size) => {
          bytes += size
        })
        const { instrument, prompt, seed } = preset.settings
        if (
          !['kick', 'snare', 'clap', 'hat', 'cymbal', 'perc'].includes(instrument) ||
          typeof prompt !== 'string' ||
          prompt.length > 240 ||
          !Number.isSafeInteger(seed)
        )
          continue
        const searchable = [file, instrument, prompt, seed].join(' ').toLowerCase()
        if (!terms.every((t) => searchable.includes(t))) continue
        if (total++ >= offset && results.length < limit) results.push({ file, instrument, prompt, seed })
      } catch {
        /* Plain WAVs, unreadable files and unrelated JSON are normal. */
      }
    }
  }
  try {
    await walk(await realpath(root), '', 0)
  } catch (e) {
    if (e.code !== 'ENOENT') throw Error('Cannot open the configured Drumform folder.')
  }
  return { results, total, truncated, next: offset + results.length < total ? offset + results.length : null }
}

export async function saveSound(folder, h, format, name) {
  const stem =
    name || 'Drumform-' + h.settings.instrument + '-' + h.settings.seed + '-' + h.digest.slice(0, 8)
  if (
    !/^[a-zA-Z0-9][a-zA-Z0-9 _-]{0,78}$/.test(stem) ||
    stem.endsWith(' ') ||
    /^(con|nul|aux|prn|com\d|lpt\d)$/i.test(stem)
  )
    throw Error('Use a short name without an extension, folders or punctuation.')
  const data = saveBytes(h, format)
  const ext = format === 'json' ? '.json' : '.wav'
  await mkdir(folder, { recursive: true })
  for (let n = 0; n < 100; n++) {
    const file = join(folder, stem + (n ? '-' + (n + 1) : '') + ext)
    let out
    try {
      out = await open(file, 'wx', 0o600)
    } catch (e) {
      if (e.code === 'EEXIST') continue
      throw e
    }
    try {
      await out.writeFile(data)
    } finally {
      await out.close()
    }
    return {
      file,
      tagged: format === 'json' || format === 'tagged' || (format === 'wav' && h.embed !== false),
      bytes: data.length,
      digest: h.digest,
    }
  }
  throw Error('Choose a new name. Existing files are kept.')
}
