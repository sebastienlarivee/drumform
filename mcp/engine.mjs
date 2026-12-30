import { spawn } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

const root = dirname(fileURLToPath(new URL('../pyproject.toml', import.meta.url)))
const win = process.platform === 'win32'
const data =
  (win ? process.env.LOCALAPPDATA : process.env.XDG_DATA_HOME) || join(homedir(), '.local', 'share')
const disabled = 'Open Drumform and enable Settings > Agents > Allow local agents in one window.'
const python = process.env.DRUMFORM_PYTHON || join(root, '.venv', win ? 'Scripts/python.exe' : 'bin/python')

// All public tool calls use a serial queue. This child is private, offline
// and has no listening socket. Return to the open Studio engine when possible.
class Offline {
  close() {
    clearTimeout(this.timer)
    const child = this.child
    this.child = null
    if (child) {
      child.stdin.end()
      child.kill()
    }
  }
  start() {
    if (!existsSync(python))
      throw Error('Open Studio, or set DRUMFORM_PYTHON to the Python executable for the installed model.')
    const child = spawn(python, ['-Bsu', join(root, 'mcp', 'worker.py')], {
      cwd: root,
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'inherit'],
      env: {
        ...process.env,
        HF_HUB_OFFLINE: '1',
        TOKENIZERS_PARALLELISM: 'false',
        OMP_NUM_THREADS: '2',
        OPENBLAS_NUM_THREADS: '1',
        MKL_NUM_THREADS: '1',
        CUBLAS_WORKSPACE_CONFIG: ':4096:8',
      },
    })
    this.child = child
    const fail = () => {
      if (this.child !== child) return
      this.child = null
      this.pending?.reject(
        Error('The offline engine stopped. Check the Drumform environment and model directory.')
      )
    }
    child.on('error', fail)
    child.on('exit', fail)
    child.stdin.on('error', fail)
    createInterface({ input: child.stdout }).on('line', (line) => {
      if (this.child !== child || !this.pending) return
      try {
        const body = JSON.parse(line)
        if (body.error) this.pending.reject(Error(body.error))
        else this.pending.resolve(body.result)
      } catch {
        this.pending.reject(Error('Unexpected reply from the offline engine.'))
      }
    })
  }
  async request(op, body) {
    clearTimeout(this.timer)
    if (!this.child) this.start()
    try {
      return await new Promise((resolve, reject) => {
        this.pending = { resolve, reject }
        this.timer = setTimeout(() => {
          this.close()
          reject(Error('Offline render timed out.'))
        }, 90000)
        this.child.stdin.write(JSON.stringify({ op, body }) + '\n')
      })
    } finally {
      this.pending = null
      clearTimeout(this.timer)
      this.timer = setTimeout(() => this.close(), 120000)
      this.timer.unref()
    }
  }
}

export class Engine {
  constructor(port) {
    this.port = port
    this.offline = new Offline()
    this.url = 'http://127.0.0.1:' + port + '/api/'
    this.key = join(data, 'drumform', 'agents', 'studio-' + port + '.token')
  }
  async http(op, body, key) {
    const headers = { 'Content-Type': 'application/json', 'X-Drumform': 'studio-v1' }
    if (key) headers['X-Drumform-Key'] = key
    const r = await fetch(this.url + op, {
      method: body ? 'POST' : 'GET',
      body: body ? JSON.stringify(body) : undefined,
      headers,
      redirect: 'error',
      signal: AbortSignal.timeout(op === 'status' ? 1400 : 90000),
    })
    if (r.status === 403 && op === 'agent') throw Error(disabled)
    const result = await r.json()
    if (!r.ok || result.error) throw Error(result.error || 'Studio could not complete this request.')
    return result
  }
  async running() {
    let result
    try {
      result = await this.http('status')
    } catch (e) {
      if (e.cause?.code === 'ECONNREFUSED') return false
      throw Error('Cannot verify the local Drumform port. Check Studio.')
    }
    if (result?.service !== 'drumform-studio-v1') throw Error('This port is not serving Drumform v1.')
    this.offline.close()
    return true
  }
  async command(data) {
    if (!(await this.running())) throw Error(disabled)
    let token
    try {
      token = readFileSync(this.key, 'utf8')
    } catch {
      throw Error(disabled)
    }
    if (!/^[a-f0-9]{64}$/.test(token)) throw Error(disabled)
    return (await this.http('agent', data, token)).result
  }
  async session() {
    const live = await this.running()
    const send = live ? this.http.bind(this) : this.offline.request.bind(this.offline)
    const config = await send('config')
    return { live, config, send }
  }
  close() {
    this.offline.close()
  }
}
