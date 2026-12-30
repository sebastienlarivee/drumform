// Optional Node 22+ tests. No browser, model weights or npm install required.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { recipe, wavBytes } from '../src/drumform/studio/web/audio.js'
import { changeControl, specification } from '../src/drumform/studio/web/controls.js'
import { analyze, layout, targetSeconds } from '../src/drumform/studio/web/envelope.js'
import { modelKit } from '../src/drumform/studio/web/files.js'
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
