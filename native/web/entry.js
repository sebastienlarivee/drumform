// This file is bundled only into the locally installed app and plug-ins.
// No HTTP server, localhost port, external navigation or embedded CLI.
const pending = new Map()
if (globalThis.chrome?.webview)
  globalThis.IPlugSendMsg = message => globalThis.chrome.webview.postMessage(message)
let sequence = 0
let fault = (msg) => { document.querySelector('#loading').textContent = msg }
let newest = 0
const byBytes = new WeakMap(), bySound = new WeakMap()

const post = (id, op, value) => IPlugSendMsg({ channel: 'drumform-v1', id, op, value: value ?? {} })
const tell = (op, value) => post(0, op, value)
function send(op, value) {
  return new Promise((resolve, reject) => {
    const id = ++sequence
    pending.set(id, { resolve, reject })
    post(id, op, value)
  })
}
globalThis.drumformReply = ({ id, value, error }) => {
  if (!id && error) return fault(error)
  const response = pending.get(id)
  pending.delete(id)
  if (!response) return
  if (error) response.reject(Error(error))
  else response.resolve(value)
}
// A freshly embedded document has an opaque origin on Windows.
if (!crypto.randomUUID) crypto.randomUUID = () =>
  '10000000-1000-4000-8000-100000000000'.replace(/[018]/g,
    c => (Number(c) ^ crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (Number(c) / 4))).toString(16))

// Editor delegate messages for the host output trim and keyboard state. The DAW
// exposes Output in its own parameter list. Preview volume is independent.
for (const name of ['SPVFD','SCVFD','SAMFD','SCMFD','SMMFD','SSMFD','OnParamChange','OnMidiMsg','OnMessage','OnParamChangeFromHost'])
  globalThis[name] = () => {}

function encoded(bytes) {
  const parts = []
  for (let i = 0; i < bytes.length; i += 24576)
    parts.push(btoa(String.fromCharCode(...bytes.subarray(i,i+24576))))
  return parts.join('')
}
function receive(hit) {
  const raw = atob(hit.audio)
  delete hit.audio
  newest = Math.max(newest,hit.token)
  const bytes = hit.bytes = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; ++i) bytes[i] = raw.charCodeAt(i)
  byBytes.set(bytes,hit)
  return hit
}
function handle(hit) {
  const { bytes, token, ...info } = hit
  return newest - token < 8 ? { token } : { info, audio: encoded(bytes) }
}

function player(scope) {
  let frame
  function stop() {
    cancelAnimationFrame(frame)
    scope.position(null)
    tell('stop')
  }
  return {
    unlock() {},
    volume(level) { tell('volume',level) },
    stop,
    play(sound, offset = 0, track = true) {
      if (!sound) return
      const hit = bySound.get(sound)
      if (!hit) return
      cancelAnimationFrame(frame)
      scope.position(null)
      tell('preview',{ hit: handle(hit), frame: Math.round(offset * 44100) })
      const time = performance.now()
      function tick() {
        const at = offset + (performance.now() - time) / 1000
        scope.position(at < sound.duration ? at : null)
        if (at < sound.duration) frame = requestAnimationFrame(tick)
      }
      if (track) tick()
    },
  }
}

function askForModel() {
  const dialog = document.querySelector('#native-model')
  const message = dialog.querySelector('p')
  const get = dialog.querySelector('.get')
  const later = dialog.querySelector('.later')
  const progress = dialog.querySelector('progress')
  return new Promise((resolve, reject) => {
    let done = false, running = false, timer
    function finish(ok) {
      done = true
      clearTimeout(timer)
      dialog.close()
      if (ok) resolve()
      else reject(Error('Download the model to generate. Saved hits still play offline.'))
    }
    function cancel() {
      if (running) send('cancel-download').catch(() => {})
      finish(false)
    }
    function fail(err) {
      running = false
      progress.hidden = true
      message.textContent = err.message || 'Could not download the model.'
      get.disabled = false
      get.textContent = 'Try again'
      later.textContent = 'Later'
    }
    async function check(begin = false) {
      try {
        const state = await send(begin ? 'download' : 'status')
        if (done) return
        if (state.ready) return finish(true)
        if (state.failed) return fail(Error(state.message))
        if (state.running) {
          running = true
          progress.hidden = false
          progress.value = state.progress
          message.textContent = state.message
          get.disabled = true
          get.textContent = Math.floor(100*state.progress) + '%'
          later.textContent = 'Pause'
        } else if (running) return fail(Error('Download paused.'))
        timer = setTimeout(check, running ? 300 : 1500)
      } catch (e) { if (!done) fail(e) }
    }
    dialog.oncancel = (e) => { e.preventDefault(); cancel() }
    later.onclick = cancel
    get.onclick = () => { clearTimeout(timer); get.disabled = true; check(true) }
    message.textContent = 'Get the 304 MiB model from Hugging Face once. Prompts and audio stay on this computer.'
    get.disabled = false
    get.textContent = 'Download model'
    later.textContent = 'Later'
    progress.hidden = true
    dialog.showModal()
    check()
  })
}

function addResizeGrip() {
  const grip = document.createElement('button')
  grip.id = 'resize-instrument'
  grip.type = 'button'
  grip.dataset.help = 'Drag the corner to resize. Double-click to reset. Your DAW may limit the size.'
  grip.setAttribute('aria-label','Resize instrument. Arrow keys adjust size. Enter resets.')
  grip.setAttribute('aria-keyshortcuts','ArrowLeft ArrowRight ArrowUp ArrowDown Home Enter')
  document.querySelector('footer').append(grip)
  let pointer
  const start = () => tell('resize',{action:'start'})
  const drag = (dx,dy) => tell('resize',{action:'drag',dx:Math.round(dx),dy:Math.round(dy)})
  const reset = () => tell('resize',{action:'default'})
  grip.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0) return
    e.preventDefault()
    grip.setPointerCapture(e.pointerId)
    // On Windows, VST3 units are pixels. Both Cocoa formats use points.
    const scale = /Windows/.test(navigator.userAgent) ? devicePixelRatio : 1
    pointer = {id:e.pointerId,x:e.screenX,y:e.screenY,scale}
    start()
  }
  grip.onpointermove = e => {
    if (pointer?.id === e.pointerId && (e.buttons & 1))
      drag((e.screenX-pointer.x)*pointer.scale,(e.screenY-pointer.y)*pointer.scale)
  }
  grip.onlostpointercapture = () => { pointer = undefined }
  grip.ondblclick = reset
  grip.onkeydown = e => {
    const delta = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key]
    if (!delta && !['Home','Enter'].includes(e.key)) return
    e.preventDefault()
    e.stopPropagation()
    if (!delta) return reset()
    start()
    const step = e.shiftKey ? 64 : 16
    drag(delta[0]*step,delta[1]*step)
  }
}

async function boot() {
  const { standalone, prefs, items, selection } = await send('open')
  const config = await send('config')
  const takes = Object.values(items).sort((a,b) => b.updated - a.updated)
  for (const item of takes) item.mini = new Float32Array(item.mini)
  let active, locks, modelRequest
  if (selection) {
    active = selection.hit = receive(selection.hit)
    locks = JSON.stringify(selection.locks)
  }
  if (!standalone) delete prefs.current
  const studio = {
    player, prefs, selection, items: takes,
    track(sound, bytes) { bySound.set(sound,byBytes.get(bytes)) },
    reload() { tell('reload') },
    select(hit, held) {
      const next = JSON.stringify(held)
      if (active === hit && next === locks) return
      active = hit
      locks = next
      tell('select', { hit: handle(hit), locks: held })
    },
    async request(op, body) {
      if (op === 'config') return config
      if ((op === 'render' || op === 'plan') && !config.ready) {
        modelRequest ??= askForModel().finally(() => { modelRequest = null })
        await modelRequest
        config.ready = true
      }
      const result = await send(op,body)
      if (op === 'render' && result.device) {
        config.device = result.device
        document.querySelector('#about').textContent =
          'Drumform v1 · ' + config.device.toUpperCase() + ' · 44.1 kHz · 24-bit PCM'
      }
      return op === 'render' ? receive(result) : result
    },
    remember(value) { tell('prefs',value) },
    async read(id) { return receive(await send('take',{id})) },
    write(item, hit, remove) {
      tell('library',{item: item && {...item,mini: Array.from(item.mini)},hit: hit && handle(hit),remove})
    }
  }
  globalThis.drumform = {
    studio,
    save: (name, bytes) => send('save', {name, audio: encoded(bytes)}),
    startDrag(name,bytes) { tell('drag',{name,audio:encoded(bytes)}) },
    openFolder() { tell('folder') },
    onDragError(fn) { fault = fn }
  }
  document.documentElement.dataset.host = standalone ? 'app' : 'plugin'
  if (!standalone) addResizeGrip()
  await import('../../src/drumform/studio/web/studio.js')
}
globalThis.drumformStart = () => {
  delete globalThis.drumformStart
  boot().catch(e => fault(e.message))
}
