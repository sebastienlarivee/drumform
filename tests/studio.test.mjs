// Optional Node 22+ tests. No browser, model weights or npm install required.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { recipe, wavBytes, withLocks } from '../src/drumform/studio/web/audio.js'
import { dialRow, edgePoint } from '../src/drumform/studio/web/cove.js'
import { changeControl, specification } from '../src/drumform/studio/web/controls.js'
import { analyze, layout, targetSeconds } from '../src/drumform/studio/web/envelope.js'
import { modelKit } from '../src/drumform/studio/web/files.js'
import {
  editPrompt,
  flipLocks,
  nextSettings,
  readLocks,
  soundKeys,
  fineKeys,
} from '../src/drumform/studio/web/locks.js'
import { prune } from '../src/drumform/studio/web/library.js'
import { RenderQueue } from '../src/drumform/studio/web/queue.js'
import files from '../desktop/files.cjs'

const preset = {
  format: 1,
  model: 'manifest',
  settings: { instrument: 'kick', seed: 48, prompt: 'low — dry' },
}
function makeWave() {
  const raw = Buffer.alloc(50)
  raw.write('RIFF')
  raw.writeUInt32LE(raw.length - 8, 4)
  raw.write('WAVEfmt ', 8)
  raw.writeUInt32LE(16, 16)
  raw.writeUInt16LE(1, 20)
  raw.writeUInt16LE(2, 22)
  raw.writeUInt32LE(44100, 24)
  raw.writeUInt32LE(264600, 28)
  raw.writeUInt16LE(6, 32)
  raw.writeUInt16LE(24, 34)
  raw.write('data', 36)
  raw.writeUInt32LE(6, 40)
  raw[44] = 35
  const body = Buffer.from(JSON.stringify(preset))
  const label = Buffer.from('DFRM    ')
  label.writeUInt32LE(body.length, 4)
  const wave = Buffer.concat([raw, label, body, Buffer.alloc(body.length % 2)])
  wave.writeUInt32LE(wave.length - 8, 4)
  return { wave: Uint8Array.from(wave), raw: Uint8Array.from(raw) }
}

test('a tagged export round trips and a plain export contains no recipe', () => {
  const { wave, raw } = makeWave()
  assert.deepEqual(recipe(wave), preset)
  assert.deepEqual(wavBytes(wave, false), raw)
  assert.deepEqual(recipe(wavBytes(wave, true)), preset)
  assert.throws(() => recipe(raw), /No Drumform/)
  assert.throws(() => recipe(wave.slice(0, -2)), /Incomplete/)
  assert.throws(() => recipe(Buffer.from('{"settings":{}}'), true))
  const config = { model: 'base', kits: [{ id: 'custom' }] }
  assert.equal(modelKit('base', config), null)
  assert.equal(modelKit('base+custom', config), 'custom')
  assert.throws(() => modelKit('base+other', config), /custom kit/)
  assert.throws(() => modelKit('other', config), /different model/)
})

test('native dragging creates a persistent file and never replaces a different one', (t) => {
  const { wave, raw } = makeWave()
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'drumform-'))
  t.after(() => {
    for (const f of fs.readdirSync(dir)) fs.unlinkSync(path.join(dir, f))
    fs.rmdirSync(dir)
  })
  const name = 'Drumform-kick-48-deadbeef.wav'
  const file = files.dragFile(dir, name, wave)
  assert.equal(files.dragFile(dir, name, wave), file)
  const plain = files.dragFile(dir, name, raw)
  assert.notEqual(file, plain)
  assert.deepEqual(fs.readFileSync(file), Buffer.from(wave))
  assert.deepEqual(fs.readFileSync(plain), Buffer.from(raw))
  assert.throws(() => files.dragFile(dir, '../' + name, wave))
  assert.throws(() => files.dragFile(dir, name, raw.slice(0, -1)))
  assert.throws(() => files.dragFile(dir, name.replace('.wav', '.json'), wave))
  assert.equal(fs.readdirSync(dir).length, 2)
})

test('a late result cannot be treated as the current revision', async () => {
  const started = [],
    completed = []
  let finish
  const queue = new RenderQueue({
    send: (job) =>
      new Promise((resolve) => {
        started.push(job.id)
        finish = resolve
      }),
    accept: (job, _res, latest) => completed.push([job.id, latest]),
    reject: () => assert.fail('unexpected failure'),
  })
  for (const id of [1, 2, 3]) {
    queue.invalidate()
    queue.schedule({ id })
  }
  assert.deepEqual(started, [1])
  finish()
  await new Promise((resolve) => setImmediate(resolve))
  assert.deepEqual(started, [1, 3])
  assert.equal(queue.current.id, 3)
  finish()
  await new Promise((resolve) => setImmediate(resolve))
  assert.deepEqual(completed, [
    [1, false],
    [3, true],
  ])
  assert.equal(queue.current, null)
})

test('older stars survive the recent take limit', () => {
  const rows = Array.from({ length: 42 }, (_, id) => ({ id, star: id === 1 || id === 41 }))
  assert.deepEqual(prune(rows, 40), [33, 34, 35, 36, 37, 38, 39])
  assert.deepEqual(prune(rows, 40, 39), [33, 34, 35, 36, 37, 38])
})

const request = () => ({
  knobs: {},
  timing: {},
  tone: {},
  width: 0.055,
  frozen: null,
  hz: null,
  semitones: 0,
})
const proposal = {
  measures: { attack: [3, 1, -3, 3], body: [5, 1, -3, 3], decay: [7, 1, -3, 3] },
  inputs: { attack: 0, body: 0, decay: 0, pitch: 0 },
  peak: [6, 0.5],
}

test('manual edits belong to this seed until the player locks a dial', () => {
  const settings = {
    ...request(),
    seed: 7,
    prompt: 'dry',
    semitones: 3,
    knobs: { body: 1.25, bass: -1 },
    width: 0,
    timing: { attack: 40 },
    tone: { bass: 1, air: -2 },
  }
  const scene = { settings, proposal, locks: readLocks(null, settings) }
  const fresh = nextSettings(scene, 8, 0.055)
  assert.deepEqual(fresh, { ...request(), seed: 8, prompt: 'dry', semitones: 3 })
  scene.locks = readLocks({ sound: ['width', 'body', 'pitch'], fine: ['air'] })
  const held = nextSettings(scene, 9, 0.055)
  assert.deepEqual(held.knobs, { body: 1.25, pitch: 0 })
  assert.deepEqual(held.tone, { air: -2 })
  assert.deepEqual(held.timing, {})
  assert.equal(held.width, 0)
  assert.equal(settings.knobs.bass, -1)
  settings.knobs.body = -0.2
  assert.equal(nextSettings(scene, 10, 0.055).knobs.body, -0.2)
  settings.hz = 72
  const hz = nextSettings(scene, 11, 0.055)
  assert.equal(hz.hz, 72)
  assert(!('pitch' in hz.knobs))
  scene.locks = flipLocks(scene.locks, false, 'pitch')
  assert.equal(nextSettings(scene, 12, 0.055).hz, null)
})

test('freeze, release one dial and unlock are independent choices in each bank', () => {
  const inputs = Object.fromEntries(soundKeys.filter((k) => k !== 'width').map((k, i) => [k, i / 10]))
  const settings = { ...request(), knobs: { bass: 2 }, width: 0.21 }
  const scene = { settings, proposal: { inputs }, locks: flipLocks(readLocks(), false) }
  assert.deepEqual(scene.locks.sound, soundKeys)
  const phrase = structuredClone(settings)
  editPrompt(scene, phrase)
  assert.deepEqual(phrase.frozen, { ...inputs, bass: 2 })
  assert.equal(settings.frozen, null)
  const kept = nextSettings(scene, 17, 0.055)
  assert.deepEqual(kept.frozen, phrase.frozen)
  assert.deepEqual(kept.knobs, {})
  assert.equal(kept.width, 0.21)
  assert.deepEqual(readLocks(null, kept).sound, soundKeys)
  assert.deepEqual(readLocks({ sound: [] }, kept).sound, [])
  scene.settings = kept
  scene.locks = flipLocks(flipLocks(scene.locks, true), false, 'body')
  const partial = nextSettings(scene, 18, 0.055)
  assert.equal(partial.frozen, null)
  assert(!('body' in partial.knobs))
  assert.equal(partial.knobs.bass, 2)
  assert.equal(Object.keys(partial.knobs).length, 10)
  assert.deepEqual(scene.locks.fine, fineKeys)
  scene.locks = flipLocks(flipLocks(scene.locks, false), false)
  const free = nextSettings(scene, 19, 0.055)
  assert.deepEqual(free.knobs, {})
  assert.equal(free.width, 0.055)
  assert.equal(free.frozen, null)
  assert.deepEqual(scene.locks.fine, fineKeys)
})

test('locks round trip without touching any audio or trusting arbitrary control names', () => {
  const { wave, raw } = makeWave()
  const locks = readLocks({ sound: ['unknown', 'bass', 'bass', '__proto__'], fine: ['air', 'width'] })
  assert.deepEqual(locks, { sound: ['bass'], fine: ['air'] })
  const tagged = withLocks(wave, locks)
  assert.deepEqual(recipe(tagged), { ...preset, studio: { locks } })
  assert.deepEqual(wavBytes(tagged, false), raw)
  const cleared = withLocks(tagged, readLocks())
  assert.deepEqual(recipe(cleared).studio.locks, readLocks())
  assert.deepEqual(wavBytes(cleared, false), raw)
  assert.deepEqual(recipe(wave), preset)
  assert.deepEqual(readLocks({ sound: 'air', fine: { attack: true } }), readLocks())
})

test('manual times stay ordered across normal, frozen and reset operations', () => {
  const state = request()
  const set = (name, value) => changeControl(state, proposal, name, false, value, 0.055)
  const spec = (name) => specification(name, false, state, proposal, 0.055)
  set('body', -1)
  set('attack', 2)
  assert.equal(spec('attack').text, '16')
  assert.equal(spec('body').text, '16')
  set('attack', null)
  assert.equal(spec('attack').text, '8')
  state.frozen = { attack: 1, body: 0, decay: 0 }
  set('attack', -2)
  set('body', -2)
  set('attack', null)
  assert.equal(spec('attack').text, '8')
  set('width', 0.001)
  assert.equal(state.width, 0)
  set('width', 0.002)
  assert.equal(state.width, 0.003)
  set('width', null)
  assert.equal(state.width, 0.055)
})

test('level curve uses energy from both channels of the completed render', () => {
  const left = new Float32Array(1000)
  const right = left.slice()
  left[12] = 0.5
  right[24] = 1
  left[810] = 0.5
  const { marks, contour } = analyze({
    channels: [left, right],
    buffer: { length: 1000, sampleRate: 44100 },
    duration: 1000 / 44100,
  })
  assert.deepEqual(marks, [12, 24, 810])
  assert(contour.every((x) => Number.isFinite(x) && x >= 0 && x <= 1))
  const state = request()
  const hit = { meta: { landmarks: { times: { attack: 20 } } } }
  assert.equal(targetSeconds('attack', false, state, proposal, hit), 0.008)
  state.semitones = 12
  state.timing.attack = 50
  assert.equal(targetSeconds('attack', true, state, proposal, hit), 0.015)
  state.keep_envelope = true
  assert.equal(targetSeconds('attack', true, state, proposal, hit), 0.03)
  for (const x of [
    [1, 2, 4],
    [6, 590, 591],
    [310, 311, 314],
  ]) {
    const labels = layout(x, 600, [70, 75, 80])
    assert(labels[0] >= 0 && labels[2] <= 520 && labels[1] - labels[0] >= 70 && labels[2] - labels[1] >= 75)
  }
})

test('curved dividers keep an eight pixel gap and even dial groups', () => {
  for (const [width, height] of [
    [700, 80],
    [1160, 136],
    [1460, 180],
  ]) {
    for (const [h, tilt, r] of [
      [height, Math.min(0.014 * width, 0.12 * height, 18.5), 13],
      [40, 6.6, 7.2],
    ]) {
      for (let i = 0; i <= 36; i++) {
        const [x1, y1] = edgePoint(width / 2, tilt, h, r, -4, i / 36)
        const [x2, y2] = edgePoint(width / 2, tilt, h, r, 4, i / 36)
        assert.ok(Math.abs(Math.hypot(x2 - x1, y2 - y1) - 8) < 0.002)
      }
    }
    for (const split of [3, 4]) {
      const { centres, divider } = dialRow(width, height, split)
      const same = centres[1] - centres[0]
      assert.equal(centres.length, 6)
      assert.ok(Math.abs(centres[0] + centres[5] - width) < 1e-6)
      assert.equal(divider, (centres[split - 1] + centres[split]) / 2)
      for (let i = 1; i < 6; i++) {
        const distance = centres[i] - centres[i - 1]
        assert.ok(i === split ? distance > same : Math.abs(distance - same) < 1e-6)
      }
    }
  }
})

test('the desktop badge and Windows shortcut use the same full-size drum mark', () => {
  const badge = files.logo({ createFromPath: (p) => fs.readFileSync(p) })
  const icon = fs.readFileSync(new URL('../desktop/drumform.ico', import.meta.url))
  assert.equal(icon.readUInt16LE(2), 1)
  const images = new Map()
  for (let i = 0; i < icon.readUInt16LE(4); i++) {
    const pos = 6 + i * 16
    const w = icon[pos] || 256
    const at = icon.readUInt32LE(pos + 12)
    const png = icon.subarray(at, at + icon.readUInt32LE(pos + 8))
    assert.equal(png.toString('ascii', 1, 4), 'PNG')
    assert.equal(png.readUInt32BE(16), w)
    assert.equal(png.readUInt32BE(20), w)
    images.set(w, png)
  }
  for (const size of [16, 20, 24, 32, 48, 64, 128, 256]) assert.ok(images.has(size))
  assert.deepEqual(images.get(256), badge)
})
