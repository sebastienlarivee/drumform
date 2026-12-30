// Locking is a choice about the next take. Keep it independent from the
// current model request so a click never changes or replays the audio.
import { names } from './controls.js'

export const soundKeys = Object.keys(names)
export const fineKeys = ['attack', 'body', 'decay', 'bass', 'low_mid', 'upper_mid', 'air']
const modelKeys = soundKeys.filter((k) => k !== 'width')

export function readLocks(raw, settings) {
  // A frozen CLI preset holds all model inputs. A plain manual edit never
  // implies a lock. Accept only the known names from local files and history.
  const keep = (field, keys) =>
    Array.isArray(raw?.[field]) ? keys.filter((k) => raw[field].includes(k)) : []
  return {
    sound: raw == null && settings?.frozen ? [...soundKeys] : keep('sound', soundKeys),
    fine: keep('fine', fineKeys),
  }
}

export function freezeModel(locks) {
  return modelKeys.every((name) => locks.sound.includes(name))
}

export function flipLocks(locks, fine, name = null) {
  const group = fine ? 'fine' : 'sound'
  const keys = fine ? fineKeys : soundKeys
  const before = locks[group]
  const selected =
    name === null
      ? before.length === keys.length
        ? []
        : [...keys]
      : keys.filter((key) => before.includes(key) !== (key === name))
  return { ...locks, [group]: selected }
}

export function inputValues(scene) {
  const { settings: s, proposal } = scene
  return Object.fromEntries(
    modelKeys.map((name) => [name, s.knobs[name] ?? s.frozen?.[name] ?? proposal?.inputs[name]])
  )
}

export function nextSettings(scene, seed, width) {
  const { settings: s, locks } = scene
  const values = inputValues(scene)
  const all = freezeModel(locks)
  const keep = (name) => locks.sound.includes(name)
  const hz = keep('pitch') ? s.hz : null
  const knobs = {}
  for (const name of modelKeys) {
    if (!all && keep(name) && !(name === 'pitch' && hz != null)) knobs[name] = values[name]
  }
  const keepEdits = (edits) =>
    Object.fromEntries(Object.entries(edits).filter(([name]) => locks.fine.includes(name)))
  return {
    ...s,
    seed,
    knobs,
    frozen: all ? values : null,
    width: keep('width') ? s.width : width,
    hz,
    timing: keepEdits(s.timing),
    tone: keepEdits(s.tone),
  }
}

// A phrase can move automatic knobs within a seed. Preserve manual edits
// for that seed and any explicitly held targets. Read the on-screen values,
// including edits awaiting Apply, rather than the last completed audio.
export function editPrompt(scene, settings) {
  const values = inputValues(scene)
  const all = freezeModel(scene.locks)
  settings.frozen = all ? values : null
  if (!all) {
    for (const name of scene.locks.sound) {
      if (name === 'width' || (name === 'pitch' && settings.hz != null)) continue
      settings.knobs[name] = values[name]
    }
  }
}
