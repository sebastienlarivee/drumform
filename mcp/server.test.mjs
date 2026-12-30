import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, readFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, basename } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'node:net'
import { Client } from '@modelcontextprotocol/client'
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio'

async function fixture(t) {
  const folder = await mkdtemp(join(tmpdir(), 'drumform-client-'))
  t.after(() => rm(folder, { recursive: true, force: true }))
  // Pick an unused port so the test never joins the musician's Studio.
  const socket = createServer()
  await new Promise((ok, bad) => socket.once('error', bad).listen(0, '127.0.0.1', ok))
  const port = socket.address().port
  await new Promise((resolve) => socket.close(resolve))
  const root = dirname(fileURLToPath(import.meta.url))
  const client = new Client({ name: 'drumform-test', version: '1.0.0' })
  const transport = new StdioClientTransport({
    command: process.execPath,
    args: [join(root, 'server.mjs'), '--port', String(port), '--library', folder],
    env: { ...process.env },
  })
  await client.connect(transport)
  t.after(() => client.close())
  const rpc = async (name, args = {}) => {
    const reply = await client.callTool({ name, arguments: args }, undefined, { timeout: 120000 })
    if (reply.isError) throw Error(reply.content[0].text)
    const data = JSON.parse(reply.content[0].text)
    data.previews = reply.content.filter((p) => p.type === 'audio').map((p) => Buffer.from(p.data, 'base64'))
    return data
  }
  return { client, rpc, folder }
}

test('stdio discovery, argument validation and search need no model or Studio', async (t) => {
  const { client, rpc, folder } = await fixture(t)
  const { tools } = await client.listTools({})
  assert.deepEqual(tools.map((t) => t.name).sort(), [
    'capture_take',
    'edit_hit',
    'engine_info',
    'find_hits',
    'hear_hits',
    'make_hit',
    'open_hit',
    'present_hit',
    'save_hit',
    'studio_control',
    'studio_state',
  ])
  assert(!tools.find((t) => t.name === 'present_hit').annotations.readOnlyHint)
  await assert.rejects(rpc('studio_state'), /Allow local agents/)
  await assert.rejects(rpc('open_hit', { file: '../outside.json' }), /relative/)
  await assert.rejects(rpc('save_hit', { clip: 'aaaaaaaaaaaa' }), /expired/)
  await assert.rejects(rpc('make_hit', { instrument: 'other', prompt: 'x' }))
  await assert.rejects(rpc('studio_control', { action: 'play' }))
  await writeFile(
    join(folder, 'demo.json'),
    JSON.stringify({ format: 1, model: 'v1', settings: { instrument: 'perc', seed: 33, prompt: 'toy' } })
  )
  const f = await rpc('find_hits', { query: 'Toy' })
  assert.equal(f.results[0].file, 'demo.json')
  assert.equal(f.total, 1)
  assert.equal(f.truncated, false)
})

test(
  'optional local engine renders, edits, listens and recalls offline',
  {
    skip: process.env.DRUMFORM_TEST_MCP_INFERENCE !== '1',
  },
  async (t) => {
    const { rpc } = await fixture(t)
    const info = await rpc('engine_info')
    assert.equal(info.engine, 'offline')
    const src = await rpc('make_hit', { instrument: 'hat', prompt: 'small dry tick', seed: 92, audio: true })
    assert.equal(src.previews[0].readUInt16LE(34), 16)
    const sculpt = await rpc('edit_hit', {
      clip: src.clip,
      sound: { width: 11 },
      tune: -3,
      keepTiming: true,
      soundLocks: ['width'],
    })
    assert.equal(sculpt.seed, src.seed)
    assert.equal(sculpt.tune, -3)
    const next = await rpc('edit_hit', { clip: sculpt.clip, seed: 93 })
    assert.equal(next.sound.width, 11)
    const both = await rpc('hear_hits', { clips: [src.clip, next.clip] })
    assert.deepEqual(both.previews[0], src.previews[0])
    assert.notDeepEqual(both.previews[0], both.previews[1])
    const saved = await rpc('save_hit', { clip: next.clip, format: 'tagged' })
    const restored = await rpc('open_hit', { file: basename(saved.file) })
    assert.equal(restored.matchesSavedAudio, true)
    assert.equal(restored.digest, next.digest)
    assert.deepEqual(restored.locks.sound, ['width'])
    const plain = await rpc('save_hit', { clip: src.clip, format: 'plain' })
    assert.equal((await readFile(plain.file)).readUInt16LE(34), 24)
    await assert.rejects(rpc('open_hit', { file: basename(plain.file) }), /No Drumform/)
  }
)
