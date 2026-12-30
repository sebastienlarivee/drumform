import { recipe, wavBytes, withLocks } from './audio.js'

export const native = Boolean(globalThis.drumform?.startDrag)
export function modelKit(model, config) {
  if (model === config.model) return null
  if (config.kits.some((item) => model === config.model + '+' + item.id))
    return model.slice(config.model.length + 1)
  if (model.startsWith(config.model + '+'))
    throw Error('This take needs a custom kit. Add its matching adapter in Settings first.')
  throw Error('This preset needs a different model version.')
}

export async function readRecipe(file, config) {
  const isJSON = /\.json$/i.test(file.name)
  if (!isJSON && !/\.wav$/i.test(file.name)) throw Error('Choose a Drumform WAV or a preset JSON.')
  if (file.size > (isJSON ? 65536 : 32 * 1024 * 1024)) throw Error('Choose a smaller Drumform preset or WAV.')
  const preset = recipe(new Uint8Array(await file.arrayBuffer()), isJSON)
  const kit = modelKit(preset.model, config)
  return { settings: preset.settings, kit, digest: preset.digest, locks: preset.studio?.locks }
}

function fileFor(hit, embed, locks, preset = false) {
  const { instrument, seed } = hit.settings
  const name = `Drumform-${instrument}-${seed}-${hit.digest.slice(0, 8)}`
  if (preset) {
    const settings = recipe(hit.bytes)
    settings.studio = { locks }
    const value = JSON.stringify(settings, null, 2) + '\n'
    return { bytes: new TextEncoder().encode(value), name: name + '.json', type: 'application/json' }
  }
  return {
    bytes: embed ? withLocks(hit.bytes, locks) : wavBytes(hit.bytes, false),
    name: name + '.wav',
    type: 'audio/wav',
  }
}

function browserURL({ name, bytes, type }) {
  const file = new File([bytes], name, { type })
  const url = URL.createObjectURL(file)
  setTimeout(() => URL.revokeObjectURL(url), 60000)
  return { file, url }
}

export async function save(hit, embed, preset, locks) {
  const data = fileFor(hit, embed, locks, preset)
  if (native) {
    const result = await window.drumform.save(data.name, data.bytes)
    if (result?.error) throw Error(result.error)
    return result?.saved
  }
  const a = document.createElement('a')
  a.href = browserURL(data).url
  a.download = data.name
  document.body.append(a)
  a.click()
  a.remove()
  return true
}

export function drag(event, hit, embed, locks) {
  const data = fileFor(hit, embed, locks)
  if (native) {
    event.preventDefault()
    window.drumform.startDrag(data.name, data.bytes)
    return
  }
  const { file, url } = browserURL(data)
  const dt = event.dataTransfer
  dt.effectAllowed = 'copy'
  dt.setData('DownloadURL', `${data.type}:${data.name}:${url}`)
  try {
    dt.items.add(file)
  } catch {
    /* Some hosts only allow the download URL. */
  }
}

export function bindDrop(zone, load) {
  let depth = 0
  const isFile = (e) => Array.from(e.dataTransfer?.types || []).includes('Files')
  const reset = () => {
    depth = 0
    zone.hidden = true
  }
  window.addEventListener('dragenter', (e) => {
    if (isFile(e)) {
      e.preventDefault()
      depth++
      zone.hidden = false
    }
  })
  window.addEventListener('dragleave', () => {
    if (--depth <= 0) reset()
  })
  window.addEventListener('dragover', (e) => {
    if (isFile(e)) {
      e.preventDefault()
      e.dataTransfer.dropEffect = 'copy'
    }
  })
  window.addEventListener('drop', (e) => {
    e.preventDefault()
    reset()
    if (e.dataTransfer.files.length) load(e.dataTransfer.files[0])
  })
  window.addEventListener('dragend', reset)
  window.addEventListener('blur', reset)
}
