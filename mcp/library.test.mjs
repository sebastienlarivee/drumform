import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, writeFile, readFile, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { findSounds, loadSound, saveSound } from './library.mjs'
import { locksFor, preview, saveBytes } from './sounds.mjs'
import { recipe } from '../src/drumform/studio/web/audio.js'
import { readLocks, soundKeys } from '../src/drumform/studio/web/locks.js'

const makeFolder = async (t) => {
  const folder = await mkdtemp(join(tmpdir(), 'drumform-audio-'))
  t.after(() => rm(folder, { recursive: true, force: true }))
  return folder
}

function stub() {
  const settings = { instrument: 'hat', prompt: 'dry bright tick', seed: 42 }
  const preset = Buffer.from(JSON.stringify({ format: 1, model: 'test', settings, digest: 'sample' }))
  const bytes = Buffer.alloc(44 + 12 + 8 + preset.length + (preset.length % 2))
  bytes.write('RIFF')
  bytes.writeUInt32LE(bytes.length - 8, 4)
  bytes.write('WAVEfmt ', 8)
  bytes.writeUInt32LE(16, 16)
  bytes.writeUInt16LE(1, 20)
  bytes.writeUInt16LE(2, 22)
  bytes.writeUInt32LE(44100, 24)
  bytes.writeUInt32LE(44100 * 6, 28)
  bytes.writeUInt16LE(6, 32)
  bytes.writeUInt16LE(24, 34)
  bytes.write('data', 36)
  bytes.writeUInt32LE(12, 40)
  bytes.writeIntLE(8388607, 44, 3)
  bytes.writeIntLE(8388607, 47, 3)
  bytes.writeIntLE(-8388608, 50, 3)
  bytes.writeIntLE(-8388608, 53, 3)
  bytes.write('DFRM', 56)
  bytes.writeUInt32LE(preset.length, 60)
  preset.copy(bytes, 64)
  return { settings, bytes: new Uint8Array(bytes), digest: 'sample', locks: readLocks({ sound: ['attack'] }) }
}

test('tagged and plain export respect privacy, original sample width and source locks', () => {
  const h = stub()
  assert.equal(recipe(saveBytes(h, 'tagged')).studio.locks.sound[0], 'attack')
  assert.equal(recipe(saveBytes(h, 'json'), true).settings.prompt, 'dry bright tick')
  h.embed = false
  const clean = saveBytes(h, 'wav')
  assert.equal(clean.length, 56)
  assert.equal(clean[34], 24)
  assert.throws(() => recipe(clean), /No Drumform/)
  const a = preview(h)
  const wav = Buffer.from(a.data, 'base64')
  assert.equal(wav.length, 48)
  assert.equal(wav.readUInt16LE(22), 1)
  assert.equal(wav.readUInt16LE(34), 16)
  assert.equal(wav.readInt16LE(44), 32767)
  assert.equal(wav.readInt16LE(46), -32768)
  assert.equal(wav.includes('DFRM'), false)
  assert.equal(h.bytes.length, stub().bytes.length)
  assert.deepEqual(locksFor(h.locks, { soundLocks: 'all' }).sound, soundKeys)
  assert.deepEqual(locksFor(h.locks, { soundLocks: [] }).sound, [])
})

test('folder search lists only tagged files with usable relative paths and pages', async (t) => {
  const dir = await makeFolder(t)
  const h = stub()
  const folder = join(dir, 'kit')
  const a = await saveSound(folder, h, 'tagged', 'Hat')
  const b = await saveSound(folder, h, 'tagged', 'Hat')
  assert.equal(a.file, join(folder, 'Hat.wav'))
  assert.equal(b.file, join(folder, 'Hat-2.wav'))
  assert.deepEqual(await readFile(a.file), Buffer.from(saveBytes(h, 'tagged')))
  await saveSound(folder, h, 'json', 'First')
  await saveSound(dir, h, 'plain', 'Audio')
  await writeFile(join(dir, 'unrelated.json'), '{"content":"private"}')
  await writeFile(join(dir, '.secret.json'), saveBytes(h, 'json'))
  const found = await findSounds(dir, { query: 'DRY 42', limit: 2 })
  assert.equal(found.total, 3)
  assert.equal(found.results.length, 2)
  assert.equal(found.next, 2)
  assert.equal(found.results[0].file, 'kit/First.json')
  const last = await findSounds(dir, { offset: found.next })
  assert.equal(last.results.length, 1)
  assert.equal(last.next, null)
  assert.equal((await findSounds(dir, { query: 'hat-2' })).total, 1)
  assert.equal((await findSounds(join(dir, 'absent'))).total, 0)
})

test('rejects path escape, unrelated presets, links outside the folder and ambiguous names', async (t) => {
  const dir = await makeFolder(t),
    folder = join(dir, 'kit')
  await mkdir(folder)
  await writeFile(join(dir, 'outside.json'), saveBytes(stub(), 'json'))
  await writeFile(join(folder, 'unknown.json'), '{}')
  const engine = {
    session() {
      assert.fail('invalid import reached the renderer')
    },
  }
  for (const path of [
    '../outside.json',
    'C:/outside.wav',
    '/tmp/outside.wav',
    'a\\..\\outside.wav',
    'x.txt',
  ]) {
    await assert.rejects(loadSound(engine, folder, path), /relative/)
  }
  await assert.rejects(loadSound(engine, folder, 'unknown.json'), /preset/)
  for (const name of ['../Bad', 'NUL', 'nested/file', 'has.ext', 'space '])
    await assert.rejects(saveSound(folder, stub(), 'tagged', name), /short name/)
  if (process.platform !== 'win32') {
    await symlink(join(dir, 'outside.json'), join(folder, 'alias.json'))
    await assert.rejects(loadSound(engine, folder, 'alias.json'), /outside/)
    assert.equal((await findSounds(folder)).total, 0)
  }
})
