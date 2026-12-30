import { mountCove } from './cove.js'
import { decode, encode, unpack, Player, Scope, thumbnail } from './audio.js'
import { changeControl, clamp, DialBank, round, signed } from './controls.js'
import { landmarks, targetSeconds } from './envelope.js'
import { bindDrop, drag, modelKit, native, readRecipe, save } from './files.js'
import { readLocks, flipLocks, freezeModel, nextSettings, editPrompt, soundKeys, fineKeys } from './locks.js'
import { editorLink } from './agent.js'
import { Library, preferences, remember } from './library.js'
import { Auditions, RenderQueue } from './queue.js'
import {
  $,
  closeMenus,
  holdHelp,
  icon,
  initUI,
  kinds,
  label,
  notify,
  on,
  paintLibrary,
  paintSettings,
  pressed,
  setSlider,
  showIdeas,
} from './view.js'

const copy = (value) => structuredClone(value)
const nextSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1
const newId = () => crypto.randomUUID()
const prefs = preferences()
const systemDark = matchMedia('(prefers-color-scheme: dark)')
function applyTheme() {
  const dark = prefs.theme === 'dark' || (prefs.theme === 'system' && systemDark.matches)
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
}
applyTheme()
const narrow = matchMedia('(max-width: 979px)')
const scope = new Scope($('scope'), $('head'))
const player = new Player(scope)
const auditions = new Auditions((sound) => player.play(sound))
const library = new Library(notify)
const instruments = new Map()
const drafts = new Map()
let side = 'B'
let config, current, gesture, reference
let seq = 0,
  previewSeq = 0,
  muted = false,
  stars = false,
  fine = !!prefs.fine,
  wantsPlay = false
let suppressAuto = false
const cadence = () => (prefs.rate > 0 ? 1000 / prefs.rate : 0)
const ready = () => Boolean(current?.proposal)
const clean = () => current?.hit && !current.dirty && !current.failure
const defaults = (kind) => config.widths[kind]

async function api(path, body) {
  const init = body
    ? {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Drumform': 'studio-v1' },
        body: JSON.stringify(body),
      }
    : {}
  let response
  try {
    response = await fetch('/api/' + path, init)
  } catch {
    throw Error('Cannot reach the local engine. Restart Drumform or try again.')
  }
  const data = await response.json()
  if (!response.ok) throw Error(data.error || 'The engine could not complete this request.')
  if (path === 'render') {
    data.bytes = unpack(data.audio)
    delete data.audio
  }
  return data
}

function starter(kind) {
  return {
    ...config.start[kind],
    shapeSeed: null,
    styleSeed: null,
    detail: config.details[kind][0],
    knobs: {},
    linked: false,
    engine: 'v1',
    tail: kind === 'cymbal' ? 'natural' : 'fixed',
    dips: true,
    hz: null,
    width: defaults(kind),
    amount: 1,
    semitones: 0,
    keep_envelope: false,
    frozen: null,
    timing: {},
    tone: {},
    pin: null,
  }
}

function scene(settings, kit = null, locks = null) {
  return {
    id: newId(),
    settings: copy(settings),
    kit,
    locks: readLocks(locks, settings),
    dirty: true,
    back: [],
    forward: [],
  }
}

function rememberCurrent() {
  if (!current) return
  instruments.set(current.settings.instrument, current)
  if (current.hit) {
    // A and B can share one unedited hit but have distinct lock choices.
    // Persist the selection the player will actually reopen.
    if (clean()) library.updateLocks(current.id, current.locks)
    prefs.current = current.id
    remember(prefs)
  }
}

function paintSide() {
  pressed($('hear-a'), side === 'A')
  pressed($('hear-b'), side === 'B')
  $('ab').hidden = !reference
  $('compare').hidden = !!reference
}

function invalidate(continuing = false) {
  ++seq
  ++previewSeq
  queue.invalidate()
  if ($('notice').firstElementChild.textContent === 'Restoring settings…') $('notice').hidden = true
  if (!continuing) auditions.cancel()
  suppressAuto = false
}

function stop() {
  wantsPlay = false
  suppressAuto = true
  ++previewSeq
  auditions.cancel()
  player.stop()
}

function play(offset = 0) {
  ++previewSeq
  auditions.cancel()
  if (!current?.sound) {
    wantsPlay = true
    return
  }
  player.play(current.sound, offset)
}

let hoverTiming = null
function paintEnvelope() {
  const key = gesture?.name ?? hoverTiming
  const name = landmarks.includes(key) ? key : null
  const visible = !!current && (!!prefs.envelope || !!name)
  const target =
    visible && name ? targetSeconds(name, fine, current.settings, current.proposal, current.hit) : null
  scope.overlayFor(visible ? { name, target } : null)
  pressed($('envelope'), prefs.envelope)
  $('wave').classList.toggle('show-level', visible)
}
function bindEnvelope() {
  on('envelope', () => {
    prefs.envelope = !prefs.envelope
    remember(prefs)
    paintEnvelope()
  })
  const check = (node) => {
    const key = node?.closest?.('.dial')?.dataset.key
    const next = landmarks.includes(key) ? key : null
    if (next === hoverTiming) return
    hoverTiming = next
    paintEnvelope()
  }
  document.addEventListener('pointerover', (e) => check(e.target))
  document.addEventListener('focusin', (e) => check(e.target))
  document.addEventListener('focusout', (e) => check(e.relatedTarget))
  document.addEventListener('pointerout', (e) => {
    if (!e.relatedTarget) check(null)
  })
}
function setWave(sound, tag) {
  scope.set(sound)
  $('loading').hidden = !!sound
  $('wave-info').textContent = sound
    ? tag ||
      (sound.buffer.numberOfChannels === 1 ? 'Mono' : 'Stereo') +
        ' · ' +
        round(sound.buffer.duration, 2) +
        ' s file'
    : ''
}

function showStatus() {
  const status = $('status')
  const job = queue.current
  const busy = job?.path === 'render' && current?.dirty && !current.failure
  status.classList.toggle('busy', !!busy)
  status.textContent = current?.failure
    ? 'Check settings'
    : busy
      ? 'Rendering'
      : current?.dirty
        ? prefs.live
          ? 'Editing…'
          : 'Edited'
        : ''
  if (!current?.sound) {
    $('loading').textContent = current?.failure
      ? 'Couldn’t render this hit.'
      : config
        ? config.device === 'cpu'
          ? 'Rendering on CPU…'
          : 'Preparing the hit…'
        : 'Connecting to Drumform…'
  }
  const exportable = Boolean(clean())
  for (const id of ['save', 'favorite', 'save-preset', 'export-settings', 'compare'])
    $(id).disabled = !exportable
  $('wave').draggable = exportable
  $('apply').hidden = !!prefs.live
  $('apply').disabled = !current?.dirty || !!busy
  $('play').disabled = !current
  $('settings-play').disabled = !current || !!busy
  $('settings-play').querySelector('span').textContent = busy
    ? 'Rendering…'
    : current?.dirty
      ? 'Apply & play'
      : 'Play'
  $('new').disabled = !current
  $('lock').disabled = !ready()
  $('pin').disabled = !exportable && !current?.settings.pin
  $('undo').disabled = !current?.back.length
  $('redo').disabled = !current?.forward.length
  const starred = library.find(current?.id)?.star
  pressed($('favorite'), starred)
  $('favorite').dataset.help = starred
    ? 'Unstar this version. Your next edit can replace it.'
    : 'Star this version to protect it. Further edits will start another take.'
  $('save').dataset.help = !exportable
    ? 'Apply or finish the current edit to save this version.'
    : prefs.embed
      ? 'Save a 24-bit WAV with the prompt and settings. Drop it here to recall this sound.'
      : 'Save plain 24-bit audio. Enable settings in WAVs under Settings for recall.'
}

function paint() {
  if (!current) return
  paintSide()
  const { settings: s, kit, proposal, locks } = current
  const frozen = freezeModel(locks)
  const kind = s.instrument
  for (const key in kinds) pressed($('kind-' + key), key === kind)
  if ($('prompt').value !== s.prompt) $('prompt').value = s.prompt
  $('clear-text').hidden = !s.prompt
  if (document.activeElement !== $('seed')) $('seed').value = s.seed
  for (const [id, value, unit] of [
    ['amount', round(s.amount * 100), '%'],
    ['suggest', round(s.suggest * 100), '%'],
    ['tune', s.semitones, ' st'],
  ]) {
    const el = $(id)
    setSlider(el, value, id === 'tune' ? 0 : Number(el.min))
    const text = (id === 'tune' ? signed(value, 1) : value) + unit
    const number = $(id + '-number')
    if (document.activeElement !== number) number.value = text
    el.setAttribute('aria-valuetext', text)
  }
  $('suggest').disabled = $('suggest-number').disabled = frozen
  $('tune').disabled = $('tune-number').disabled = $('keep').disabled = s.hz != null
  $('keep').checked = s.keep_envelope
  for (const [id, disabled, message] of [
    ['shape', frozen, 'Knobs are frozen. Unfreeze them to let the prompt move the starting controls.'],
    ['transposition', s.hz != null, 'Target kick frequency is on. Turn it off in Settings to enable Tune.'],
    [
      'timing-label',
      s.hz != null,
      'Keep timing applies to Tune. Turn off Target kick frequency in Settings first.',
    ],
  ]) {
    const el = $(id)
    el.dataset.normal ||= el.dataset.help
    el.dataset.help = disabled ? message : el.dataset.normal
  }
  pressed($('live'), prefs.live)
  pressed($('sound'), !fine)
  pressed($('fine'), fine)
  $('fine').classList.toggle(
    'edited',
    !!locks.fine.length || !!s.pin || Object.keys(s.timing).length + Object.keys(s.tone).length > 0
  )
  $('sound').classList.toggle(
    'edited',
    !!locks.sound.length ||
      !!s.frozen ||
      s.hz != null ||
      s.width !== defaults(kind) ||
      Object.keys(s.knobs).length > 0
  )
  $('bank').hidden = fine
  $('fine-bank').hidden = $('pin').hidden = !fine
  const count = (fine ? locks.fine : locks.sound).length
  const full = count === (fine ? fineKeys : soundKeys).length
  const key = fine ? 'edits' : 'knobs'
  pressed($('lock'), full)
  $('lock').querySelector('span').textContent = (full ? 'Unfreeze ' : 'Freeze ') + key
  $('lock').dataset.help = full
    ? 'Release all ' + key + ' in this bank. This take stays as it is.'
    : 'Carry all ' + key + ' in this bank to new takes. You can still turn them.'
  $('release-locks').hidden = !count || full
  $('release-locks').querySelector('span').textContent = count + ' locked'
  $('release-locks').dataset.help =
    'Release all individual locks in this bank without changing the current sound.'
  const held = locks.fine.length + locks.sound.length
  $('new').dataset.help = held
    ? 'Roll a new seed with this prompt, tuning and ' +
      held +
      ' locked ' +
      (held === 1 ? 'knob.' : 'knobs.') +
      ' Other dials start fresh.'
    : 'Roll a new seed with your prompt and tuning. Dials start fresh unless you lock them.'
  pressed($('pin'), s.pin)
  $('reset').dataset.help = fine
    ? 'Reset timing and tone, release these locks and unpin fine targets.'
    : 'Reset Sound knobs and width to the seed and prompt defaults. Releases frozen knobs and kick targeting.'
  $('device').textContent = (kit ? 'Kit · ' : '') + config.device.toUpperCase() + ' · 44.1 kHz'
  $('device').dataset.help = kit
    ? 'Custom kit active. Open Settings to change it.'
    : 'Drumform v1 · ' + config.device.toUpperCase() + ' · 44.1 kHz, 24-bit WAV'
  if (proposal) dials.sync(s, proposal, defaults(kind), locks)
  paintEnvelope()
  $('bank').inert = $('fine-bank').inert = !proposal
  if ($('preferences').open) paintSettings(config, s, kit, clean() ? current.hit : null)
  showStatus()
}

function repaintList(scroll = false) {
  paintLibrary(library.items, current?.id, stars, {
    preview,
    recall: (item) => recall(item).catch((e) => notify(e.message)),
    star,
    drafts,
  })
  if (scroll) $('list').scrollTop = 0
}

function commit(hit, sound) {
  if (drafts.get(current.id) === current) drafts.delete(current.id)
  current.hit = hit
  current.sound = sound
  current.proposal = hit.proposal
  current.settings = copy(hit.settings)
  current.dirty = false
  current.failure = false
  current.frame = null
  if (current.protect || reference?.id === current.id || library.find(current.id)?.star) {
    current.id = newId()
    current.protect = false
  }
  library.put(current.id, hit, thumbnail(sound), current.locks, current.id, reference?.id)
  rememberCurrent()
  setWave(sound)
  paint()
  repaintList(true)
}

function accepted(job, data, latest) {
  const moving = gesture && gesture === job.gesture
  if (!latest && (!moving || job.path !== 'render')) return
  if (job.path === 'plan') {
    current.proposal = data.proposal
    paint()
    return
  }
  const sound = decode(data.bytes, data.meta.rate.origin)
  if (moving) {
    if (latest) current.frame = { hit: data, sound }
    setWave(sound, 'Preview')
  } else commit(data, sound)
  if (!suppressAuto && (wantsPlay || job.listen))
    auditions.trigger(sound, wantsPlay || !job.auto ? 0 : cadence())
  wantsPlay = false
}
function rejected(job, error) {
  current.failure = true
  paint()
  if (current.sound) setWave(current.sound)
  notify(error.message, () => render(true), 0)
}

const queue = new RenderQueue({
  send: (job) => api(job.path, job.body),
  accept: accepted,
  reject: rejected,
})

function schedule(path, listen, auto, wait = 0) {
  const body = { settings: copy(current.settings), kit: current.kit }
  queue.schedule({ path, body, listen, auto, gesture }, wait, gesture && auto ? cadence() : 0)
  showStatus()
}
function render(listen) {
  if (!current) return
  invalidate()
  current.failure = false
  $('notice').hidden = true
  schedule('render', listen, false)
}

function activate(next, listen = true, swap = false) {
  if (current?.dirty && current.hit && next !== current) drafts.set(current.id, current)
  if (!swap && reference) {
    if (next === reference) return switchSide(side === 'A' ? 'B' : 'A')
    // New takes go into B, leaving the reference in A available.
    if (side === 'A') {
      reference = current
      side = 'B'
    }
  }
  stop()
  invalidate()
  closeMenus()
  $('notice').hidden = true
  gesture = null
  holdHelp(null)
  current = next
  rememberCurrent()
  const kind = current.settings.instrument
  showIdeas(kind, (text) => change((s) => (s.prompt = text)))
  setWave(current.sound)
  paint()
  repaintList()
  if (current.dirty) {
    if (!current.hit || prefs.live) render(listen)
    else {
      schedule('plan', false, false)
      if (listen) play()
    }
  } else if (listen) play()
}

function select(kind) {
  if (!config || gesture) return
  if (narrow.matches) showTakes(false)
  if (current?.settings.instrument === kind) {
    play()
    return
  }
  const cached = instruments.get(kind)
  if (cached?.hit && !library.find(cached.id)) cached.protect = true
  activate(cached || scene(starter(kind)))
}
function newTake(seed = nextSeed()) {
  if (!current || gesture) return
  const request = nextSettings(current, seed, defaults(current.settings.instrument))
  const next = scene(request, current.kit, current.locks)
  next.proposal = current.proposal
  stars = false
  activate(next)
}

// Undo captures gestures and completed phrases, not the stream of mouse moves.
function snapshot() {
  return { settings: copy(current.settings), kit: current.kit, locks: current.locks }
}
function previous(mode) {
  const now = performance.now()
  const group = (mode === 'repeat' || mode === 'text') && current.group === mode && now - current.when < 600
  if (!group && !(mode === 'move' && gesture?.edited)) {
    current.back.push(snapshot())
    if (current.back.length > 60) current.back.shift()
  }
  if (gesture) gesture.edited = true
  current.forward.length = 0
  current.when = now
  current.group = mode
}

function refresh(mode) {
  invalidate(mode === 'move' && !!gesture)
  if (current.failure) $('notice').hidden = true
  current.failure = false
  current.frame = null
  current.dirty = true
  paint()
  if (mode === 'move' && (!prefs.live || !prefs.rate)) return
  const wait = mode === 'text' ? 420 : mode === 'repeat' ? 70 : 0
  if (prefs.live) schedule('render', true, true, wait)
  else schedule('plan', false, false, Math.max(60, wait))
}
function change(edit, mode = 'commit', locks = null) {
  if (!current) return
  const next = copy(current.settings)
  edit(next)
  if (current.proposal && ['prompt', 'amount', 'suggest'].some((k) => current.settings[k] !== next[k]))
    editPrompt(current, next)
  if (JSON.stringify(next) === JSON.stringify(current.settings)) {
    if (locks) setLocks(locks)
    return
  }
  previous(mode)
  if (locks) current.locks = locks
  current.settings = next
  refresh(mode)
}

function begin(node) {
  gesture = { edited: false, name: node.dataset.key || '' }
  holdHelp(node)
}
function finish() {
  const changed = gesture?.edited
  gesture = null
  holdHelp(null)
  paintEnvelope()
  if (!changed) return
  if (current.frame) commit(current.frame.hit, current.frame.sound)
  else {
    auditions.cancel()
    if (!queue.current) {
      if (prefs.live) schedule('render', true, true)
      else schedule('plan', false, false)
    }
  }
}
const dials = new DialBank({
  ready,
  gesture: begin,
  release: finish,
  notice: notify,
  lock: (detail, name) => setLocks(flipLocks(current.locks, detail, name)),
  edit: (name, detail, value, mode) =>
    change((s) => {
      if (!detail && landmarks.includes(name) && !s.frozen) {
        for (const key of landmarks) {
          if (key !== name && current.locks.sound.includes(key)) s.knobs[key] ??= current.proposal.inputs[key]
        }
      }
      changeControl(s, current.proposal, name, detail, value, defaults(s.instrument))
      if (
        mode === 'commit' &&
        !detail &&
        landmarks.includes(name) &&
        value != null &&
        Math.abs(value - s.knobs[name]) > 0.0001
      ) {
        const [mu, sd] = current.proposal.measures[name]
        const ms = round(2 ** (mu + sd * s.knobs[name]), 1)
        notify(
          'Limited to ' + ms + ' ms. Keep Attack, Body and Decay in order and within their ranges.',
          null,
          3800
        )
      }
    }, mode),
})

function undo(redo = false) {
  if (!current || gesture) return
  const from = redo ? current.forward : current.back
  const to = redo ? current.back : current.forward
  if (!from.length) return
  to.push(snapshot())
  const target = from.pop()
  current.group = null
  if (target.kit === current.kit && JSON.stringify(target.settings) === JSON.stringify(current.settings)) {
    setLocks(target.locks, false)
    return
  }
  current.locks = target.locks
  current.kit = target.kit
  current.settings = target.settings
  if (
    current.hit &&
    modelKit(current.hit.model, config) === current.kit &&
    JSON.stringify(current.hit.settings) === JSON.stringify(current.settings)
  ) {
    invalidate()
    current.dirty = current.failure = false
    current.proposal = current.hit.proposal
    library.updateLocks(current.id, current.locks)
    setWave(current.sound)
    paint()
    if (prefs.live) play()
  } else refresh('commit')
}

function apply() {
  if (!current) return
  if (clean()) play()
  else if (queue.current?.path === 'render') {
    wantsPlay = true
    suppressAuto = false
    if (queue.next) {
      queue.next.due = 0
      queue.flush()
    }
  } else render(true)
}

function clearBank() {
  return { ...current.locks, [fine ? 'fine' : 'sound']: [] }
}
function setLocks(locks, record = true) {
  if (!current || gesture || JSON.stringify(locks) === JSON.stringify(current.locks)) return
  if (record) previous('locks')
  current.locks = locks
  if (clean()) library.updateLocks(current.id, locks)
  paint()
  holdHelp(null)
}
function reset() {
  change(
    (s) => {
      if (fine) {
        s.timing = {}
        s.tone = {}
        s.pin = null
      } else {
        s.knobs = {}
        s.frozen = null
        s.width = defaults(s.instrument)
        s.hz = null
      }
    },
    'commit',
    clearBank()
  )
}
function togglePin() {
  change((s) => (s.pin = s.pin ? null : copy(current.hit.meta.landmarks)))
}
function toggleLive() {
  if (!current || gesture) return
  prefs.live = !prefs.live
  remember(prefs)
  auditions.cancel()
  if (current.dirty) {
    if (prefs.live) render(true)
    else if (current.hit) {
      invalidate()
      schedule('plan', false, false)
    }
  }
  paint()
}

function bindFaders() {
  for (const [id, key, scale, start] of [
    ['amount', 'amount', 100, 1],
    ['suggest', 'suggest', 100, null],
    ['tune', 'semitones', 1, 0],
  ]) {
    const el = $(id)
    const number = $(id + '-number')
    const read = () => round(current.settings[key] * scale, 1)
    bindNumber(
      number.id,
      read,
      (v) => change((s) => (s[key] = round(v / scale, 3))),
      Number(el.min),
      Number(el.max),
      id !== 'tune'
    )
    number.onfocus = () => {
      number.value = read()
      number.select()
    }
    number.onpointerup = (e) => {
      if (number.selectionStart === number.selectionEnd) number.select()
      e.preventDefault()
    }
    const blur = number.onblur
    number.onblur = () => {
      blur()
      paint()
    }
    el.onpointerdown = (e) => {
      if (e.button !== 0 || !current) return
      begin(el.parentElement)
      el.setPointerCapture(e.pointerId)
    }
    el.oninput = () => change((s) => (s[key] = Number(el.value) / scale), gesture ? 'move' : 'repeat')
    el.onlostpointercapture =
      el.onpointerup =
      el.onpointercancel =
        () => {
          if (gesture) finish()
        }
    el.ondblclick = () => change((s) => (s[key] = start ?? config.start[s.instrument].suggest))
  }
  $('keep').onchange = () => change((s) => (s.keep_envelope = $('keep').checked))
}

function bindNumber(id, read, set, min = 0, max = 2147483647, integer = true) {
  const input = $(id)
  input.onfocus = () => input.select()
  input.onkeydown = (e) => {
    if (e.key === 'Enter' || e.key === 'Escape') {
      e.stopPropagation()
      e.preventDefault()
      if (e.key === 'Escape') input.value = read()
      input.blur()
    }
  }
  input.onblur = () => {
    if (!current || input.disabled) return
    const v = Number(input.value)
    if (
      !input.value.trim() ||
      !Number.isFinite(v) ||
      v < min ||
      v > max ||
      (integer && !Number.isInteger(v))
    ) {
      notify('Enter ' + (integer ? 'a whole number' : 'a value') + ' from ' + min + ' to ' + max + '.')
      input.value = read()
    } else if (v !== read()) set(v)
    else input.value = v
  }
}

function setVolume() {
  setSlider($('volume'), prefs.volume)
  const silent = muted || !prefs.volume
  $('mute').replaceChildren(icon(silent ? 'mute' : 'sound'))
  label($('mute'), silent ? 'Unmute preview' : 'Mute preview')
  player.volume(silent ? 0 : prefs.volume / 100)
}
function showTakes(show) {
  const drawer = show && narrow.matches
  const hadFocus = $('takes').contains(document.activeElement)
  $('takes').hidden = !show
  $('kinds').inert = $('instrument').inert = drawer
  if (!show && hadFocus) $('show-takes').focus({ preventScroll: true })
  if (drawer) $('stars-only').focus({ preventScroll: true })
  pressed($('show-takes'), show)
  if (!narrow.matches) {
    prefs.takes = show
    remember(prefs)
  }
  if (show) repaintList()
}
function star(id) {
  library.toggle(id, current?.id, reference?.id)
  if (current?.id === id && !library.find(id)?.star && reference?.id !== id) current.protect = false
  repaintList()
  showStatus()
}
async function preview(item) {
  const token = ++previewSeq
  suppressAuto = true
  auditions.cancel()
  try {
    const hit = await library.read(item.id)
    if (token === previewSeq) player.play(decode(hit.bytes, hit.meta.rate.origin), 0, false)
  } catch (e) {
    notify(e.message)
  }
}

async function recall(item, listen = true) {
  if (narrow.matches) showTakes(false)
  if (item.id === current?.id) {
    if (listen) play()
    return
  }
  if (item.id === reference?.id) return switchSide(side === 'A' ? 'B' : 'A')
  const draft = drafts.get(item.id)
  if (draft) return activate(draft, listen)
  const token = ++seq
  const hit = await library.read(item.id)
  if (token !== seq) return
  const kit = modelKit(hit.model, config)
  const selected = scene(hit.settings, kit, item.locks)
  Object.assign(selected, {
    id: item.id,
    hit,
    dirty: false,
    sound: decode(hit.bytes, hit.meta.rate.origin),
    proposal: hit.proposal,
    protect: true,
  })
  activate(selected, listen)
  if (narrow.matches) showTakes(false)
}

async function openFile(file) {
  if (!file || !config) return
  closeMenus()
  const token = ++seq
  try {
    const body = await readRecipe(file, config)
    if (token !== seq) return
    const { settings, kit, digest } = body
    // Render first. Invalid or unavailable presets cannot replace the editor.
    notify('Restoring settings…', null, 0)
    const hit = await api('render', { settings, kit })
    if (token !== seq) return
    const sound = decode(hit.bytes, hit.meta.rate.origin)
    const restored = scene(hit.settings, kit, body.locks)
    Object.assign(restored, { hit, sound, proposal: hit.proposal, dirty: false })
    library.put(restored.id, hit, thumbnail(sound), restored.locks)
    stars = false
    activate(restored)
    if (narrow.matches) showTakes(false)
    if (digest && hit.digest !== digest)
      notify('Settings restored. The new audio differs from the saved render.')
    else notify('Restored the prompt, seed and controls.', null, 2600)
  } catch (e) {
    if (token === seq) notify(e.message)
  }
}
function chooseFile() {
  closeMenus()
  $('preferences').close()
  $('open-file').click()
}
async function exportFile(preset = false) {
  closeMenus()
  if (!clean()) {
    notify('Apply the latest edits before saving this version.')
    return
  }
  try {
    await save(current.hit, prefs.embed, preset, current.locks)
  } catch (e) {
    notify(e.message)
  }
}

function bindFiles() {
  on('open', chooseFile)
  on('open-settings', chooseFile)
  on('load', chooseFile)
  on('save', () => exportFile())
  on('save-preset', () => exportFile(true))
  on('export-settings', () => exportFile(true))
  $('open-file').onchange = (e) => {
    openFile(e.target.files[0])
    e.target.value = ''
  }
  bindDrop($('drop'), (file) => {
    document.querySelector('dialog[open]')?.close()
    openFile(file)
  })
  $('wave').dataset.help = native
    ? 'Click to play, Shift + click to seek, or drag the WAV to a sampler, DAW or folder. Drag files stay in Music / Drumform.'
    : 'Click to play or Shift + click to seek. Try dragging a WAV to a folder. Use Save WAV if the browser blocks the drop.'
  $('wave').onclick = (e) => {
    const b = $('wave').getBoundingClientRect()
    play(
      e.shiftKey && current?.sound
        ? current.sound.duration * clamp((e.clientX - b.left) / b.width, 0, 0.999)
        : 0
    )
  }
  $('wave').onkeydown = (e) => {
    if (e.key === 'Enter') play()
  }
  $('wave').ondragstart = (e) => {
    if (!clean()) {
      e.preventDefault()
      return
    }
    try {
      drag(e, current.hit, prefs.embed, current.locks)
    } catch (error) {
      e.preventDefault()
      notify(error.message)
    }
  }
  if (native) {
    window.drumform.onDragError((message) => notify(message))
    $('folder').hidden = false
    on('folder', () => window.drumform.openFolder())
  }
}

function bindHistory() {
  on('undo', () => undo())
  on('redo', () => undo(true))
  on('show-takes', () => showTakes($('takes').hidden))
  on('hide-takes', () => showTakes(false))
  narrow.onchange = () => showTakes(!narrow.matches && prefs.takes === true)
  document.addEventListener('pointerdown', (e) => {
    if (narrow.matches && !$('takes').hidden && !e.target.closest('aside,#show-takes,dialog'))
      showTakes(false)
  })
  on('favorite', () => {
    if (clean()) star(current.id)
  })
  on('stars-only', () => {
    stars = !stars
    repaintList(true)
  })
  on('clear-history', () => {
    closeMenus()
    $('confirm').showModal()
  })
  on('clear-confirm', () => {
    library.clear(current?.id, reference?.id)
    for (const id of drafts.keys()) if (!library.find(id)) drafts.delete(id)
    $('confirm').close()
    for (const [key, entry] of instruments) {
      if (entry !== current && !library.find(entry.id)) instruments.delete(key)
    }
    repaintList()
  })
}

function setKit(key) {
  if (key === current.kit) return
  previous('commit')
  current.kit = key
  if (key) current.settings.styleSeed = null
  refresh('commit')
  paintSettings(config, current.settings, key, null)
}
async function addKit(file) {
  if (!file) return
  try {
    if (!/\.safetensors$/i.test(file.name) || file.size > 16384)
      throw Error('Choose a small Drumform kit adapter (.safetensors).')
    const upload = encode(new Uint8Array(await file.arrayBuffer()))
    const data = await api('install', { name: file.name.replace(/\.safetensors$/i, ''), file: upload })
    config.kits = data.kits
    const item = config.kits.find((k) => k.id === data.selected)
    if (item.instrument === current.settings.instrument) setKit(item.id)
    else notify('Kit added. Switch to ' + kinds[item.instrument] + ' to use it.')
  } catch (e) {
    notify(e.message)
  }
}
function bindSettings() {
  on('settings-play', apply)
  on('settings-button', () => {
    if (!current) return
    paintSettings(config, current.settings, current.kit, clean() ? current.hit : null)
    $('preferences').showModal()
  })
  on('guide-button', () => $('guide').showModal())
  on('add-kit', () => $('kit-file').click())
  $('kit-file').onchange = (e) => {
    addKit(e.target.files[0])
    e.target.value = ''
  }
  $('kit').onchange = (e) => setKit(e.target.value || null)
  $('detail').onchange = (e) => change((s) => (s.detail = e.target.value))
  $('tail').onchange = (e) => change((s) => (s.tail = e.target.value))
  $('dips').onchange = (e) => change((s) => (s.dips = e.target.checked))
  $('target').onchange = (e) =>
    change((s) => {
      if (e.target.checked) {
        s.hz = clamp(Math.round(current.hit?.measured.pitch || 55), 32, 146)
        s.semitones = 0
        s.keep_envelope = false
        delete s.knobs.pitch
      } else s.hz = null
    })
  bindNumber(
    'hz',
    () => current.settings.hz,
    (v) => change((s) => (s.hz = round(v, 1))),
    32,
    146,
    false
  )
  $('own-style').onchange = (e) => change((s) => (s.styleSeed = e.target.checked ? nextSeed() : null))
  bindNumber(
    'style-seed',
    () => current.settings.styleSeed,
    (v) => change((s) => (s.styleSeed = v))
  )
  on('roll-style', () => change((s) => (s.styleSeed = nextSeed())))
  const updateTheme = () => {
    applyTheme()
    scope.draw()
    repaintList()
  }
  $('theme').value = prefs.theme || 'light'
  $('theme').onchange = (event) => {
    prefs.theme = event.target.value
    remember(prefs)
    updateTheme()
  }
  systemDark.addEventListener('change', () => {
    if (prefs.theme === 'system') updateTheme()
  })
  $('cadence').value = prefs.rate
  $('cadence').onchange = (e) => {
    prefs.rate = Number(e.target.value)
    remember(prefs)
  }
  $('embed').checked = prefs.embed
  $('embed').onchange = (e) => {
    prefs.embed = e.target.checked
    remember(prefs)
    showStatus()
  }
  $('drag-note').textContent = native
    ? 'Dragging writes a real file to Music / Drumform. Projects may depend on those files, so they stay there.'
    : 'Drag support depends on your browser and the target app. The desktop window supports native file dragging.'
  $('about').textContent = 'Drumform v1 · ' + config.device.toUpperCase() + ' · 44.1 kHz · 24-bit PCM'
}

// Reading a sound transfers its recipe and measurements, never a browsing
// path or the audio bytes. Revisions protect the musician during a render.
let editorStamp, editorVersion
function version() {
  const stamp = JSON.stringify([
    seq,
    current?.id,
    current?.hit?.digest,
    current?.locks,
    current?.dirty,
    side,
    reference?.id,
    library.find(current?.id)?.star,
  ])
  if (editorStamp !== stamp) {
    editorStamp = stamp
    editorVersion = newId()
  }
  return editorVersion
}
function sharedSound(id, hit, locks) {
  const { inputs, measures, peak } = hit.proposal
  return {
    id,
    model: hit.model,
    settings: hit.settings,
    digest: hit.digest,
    proposal: { inputs, measures, peak },
    marks: hit.meta.landmarks,
    locks: readLocks(locks, hit.settings),
    star: !!library.find(id)?.star,
    embed: prefs.embed,
  }
}
function editorBusy() {
  return (
    !clean() ||
    !!gesture ||
    !!document.querySelector('dialog[open]') ||
    (document.hasFocus() &&
      document.activeElement?.matches(
        'input:not([type=range]):not([type=checkbox]),textarea,[contenteditable]'
      ))
  )
}
function editorState(request = {}) {
  const result = {
    revision: version(),
    busy: !!editorBusy(),
    comparison: reference ? side : null,
    current: clean() ? sharedSound(current.id, current.hit, current.locks) : null,
  }
  if (request.limit) {
    const list = library.items.filter((item) => !request.starred || item.star)
    const start = Math.max(0, Math.trunc(request.offset) || 0)
    result.total = list.length
    result.takes = list
      .slice(start, start + Math.min(12, Math.max(1, request.limit)))
      .map(({ id, serial, kind, seed, prompt, star }) => ({ id, serial, kind, seed, prompt, star }))
  }
  return result
}
async function editorCommand(cmd, active) {
  function guard() {
    if (!active()) throw Error('The request expired. Read the editor again.')
    if (cmd.revision !== version()) throw Error('The editor changed. Read the current take before applying.')
    if (editorBusy()) throw Error('Studio is busy. Finish the edit or close the dialog first.')
  }
  if (cmd.op === 'state') return editorState(cmd)
  if (cmd.op === 'take') {
    const item = library.find(cmd.id)
    if (!item) throw Error('This take is no longer in the library.')
    const hit = await library.read(item.id)
    if (!active() || library.find(item.id) !== item || item.digest !== hit.digest)
      throw Error('The take changed. Read the list again.')
    return sharedSound(item.id, hit, item.locks)
  }
  guard()
  if (cmd.op === 'present') {
    if (!['compare', 'select', 'add'].includes(cmd.mode)) throw Error('Unknown presentation mode.')
    if (cmd.mode !== 'add' && reference)
      throw Error('A/B is already in use. Add to Takes instead or close A/B.')
    const kit = modelKit(cmd.model, config)
    const hit = await api('render', { settings: cmd.settings, kit })
    guard()
    if (hit.digest !== cmd.digest) throw Error('The preview changed. Re-render it with this Studio engine.')
    const sound = decode(hit.bytes, hit.meta.rate.origin)
    const take = Object.assign(scene(hit.settings, kit, cmd.locks), {
      hit,
      sound,
      proposal: hit.proposal,
      dirty: false,
    })
    if (cmd.mode === 'compare') setReference(false)
    library.put(take.id, hit, thumbnail(sound), take.locks, current.id, reference?.id)
    if (cmd.mode === 'add') repaintList(true)
    else {
      stars = false
      activate(take, false)
    }
    notify(
      cmd.mode === 'compare' ? 'Agent variation on B. Your original is on A.' : 'Agent added a new take.',
      null,
      2400
    )
    return { added: take.id, ...editorState() }
  }
  if (cmd.op === 'play') play()
  else if (cmd.op === 'stop') stop()
  else if (cmd.op === 'locks') setLocks(readLocks(cmd.locks))
  else if (cmd.op === 'star') {
    if (typeof cmd.star !== 'boolean') throw Error('Choose whether to star this take.')
    if (library.find(current.id)?.star !== cmd.star) star(current.id)
  } else if (cmd.op === 'select') {
    if (!reference || !['A', 'B'].includes(cmd.side)) throw Error('Choose an available A/B side.')
    if (side !== cmd.side) {
      if (reference.dirty) throw Error('The other side has a draft.')
      switchSide(cmd.side, false)
    }
  } else throw Error('Unknown editor command.')
  return editorState()
}

function switchSide(next, listen = true) {
  if (!reference || gesture) return
  if (next === side) {
    play()
    return
  }
  const previous = current
  const selected = reference
  reference = previous
  side = next
  if (selected.hit && !library.find(selected.id)) {
    library.put(selected.id, selected.hit, thumbnail(selected.sound), selected.locks)
  }
  activate(selected, listen, true)
}

function setReference(show = true) {
  if (!clean()) return
  const { hit, sound, kit, id, proposal } = current
  reference = Object.assign(scene(hit.settings, kit, current.locks), {
    id,
    hit,
    sound,
    proposal,
    dirty: false,
    protect: true,
  })
  side = 'B'
  paintSide()
  if (show)
    notify(
      'A stored. Edit B, then switch between versions. The selected version plays and saves.',
      null,
      3200
    )
}
function bindCompare() {
  on('compare', () => setReference())
  on('hear-a', () => switchSide('A'))
  on('hear-b', () => switchSide('B'))
  on('unset-a', () => {
    reference = null
    side = 'B'
    paintSide()
  })
}

function bindKeys() {
  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.isComposing || document.querySelector('dialog[open]')) return
    if (narrow.matches && !$('takes').hidden && e.key === 'Tab') {
      const items = Array.from($('takes').querySelectorAll('button:not(:disabled)')).filter(
        (b) => b.offsetWidth
      )
      const index = items.indexOf(document.activeElement)
      e.preventDefault()
      items[(index + (e.shiftKey ? -1 : 1) + items.length) % items.length]?.focus()
      return
    }
    const typing = e.target.matches(
      'input:not([type=range]):not([type=checkbox]),textarea,select,[contenteditable]'
    )
    const mod = e.ctrlKey || e.metaKey
    const key = e.key.toLowerCase()
    if (e.key === 'Escape') {
      if (closeMenus()) return
      if (narrow.matches && !$('takes').hidden) {
        showTakes(false)
        return
      }
      if (typing) {
        e.target.blur()
        return
      }
      stop()
      return
    }
    if (mod && ['s', 'o', 'enter'].includes(key)) {
      e.preventDefault()
      if (e.repeat) return
      if (key === 's') exportFile()
      if (key === 'o') chooseFile()
      if (key === 'enter') newTake()
      return
    }
    if (typing) return
    if (narrow.matches && !$('takes').hidden && e.key !== 'Enter' && e.code !== 'Space') return
    if (mod && (key === 'z' || key === 'y')) {
      e.preventDefault()
      undo(key === 'y' || e.shiftKey)
    } else if (e.target.matches('input[type=checkbox]') && e.key === 'Enter') {
      e.preventDefault()
      e.target.click()
    } else if (e.code === 'Space' && !mod && !e.altKey) {
      e.preventDefault()
      if (!e.repeat) play()
    } else if (key === 'e' && !mod && !e.altKey && !e.repeat) {
      e.preventDefault()
      $('envelope').click()
    } else if (e.key === '?') {
      e.preventDefault()
      $('guide').showModal()
    }
  })
}

function bind() {
  bindFaders()
  bindEnvelope()
  bindHistory()
  bindFiles()
  bindKeys()
  bindSettings()
  bindCompare()
  editorLink({ toggle: $('agents'), status: $('agent-status'), prefs, remember, execute: editorCommand })
  on('play', () => play())
  on('stop', stop)
  on('new', () => newTake())
  on('apply', apply)
  on('live', toggleLive)
  for (const bank of ['sound', 'fine']) {
    on(bank, () => {
      fine = prefs.fine = bank === 'fine'
      remember(prefs)
      paint()
    })
  }
  on('lock', () => setLocks(flipLocks(current.locks, fine)))
  on('release-locks', () => setLocks(clearBank()))
  on('pin', togglePin)
  on('reset', reset)
  on('clear-text', () => {
    change((s) => (s.prompt = ''))
    $('prompt').focus()
  })
  $('prompt').oninput = (e) => change((s) => (s.prompt = e.target.value), 'text')
  $('prompt').onkeydown = (e) => {
    if (e.key === 'Enter' && !e.isComposing && !(e.ctrlKey || e.metaKey)) {
      e.preventDefault()
      $('prompt').blur()
      apply()
    }
  }
  bindNumber('seed', () => current.settings.seed, newTake)
  $('volume').oninput = (e) => {
    prefs.volume = Number(e.target.value)
    muted = false
    remember(prefs)
    setVolume()
  }
  on('mute', () => {
    if (!prefs.volume) {
      prefs.volume = 60
      muted = false
    } else muted = !muted
    setVolume()
  })
  setVolume()
  for (const event of ['pointerdown', 'keydown']) {
    window.addEventListener(event, () => player.unlock(), { capture: true })
  }
}

async function start() {
  initUI(select)
  mountCove()
  document.fonts.ready.then(() => scope.draw())
  $('kinds').inert = $('instrument').inert = true
  $('settings-button').disabled = true
  $('live').disabled = true
  showStatus()
  const [result] = await Promise.all([api('config'), library.open()])
  config = result
  prefs.live ??= config.device === 'cuda'
  prefs.embed ??= true
  prefs.rate ??= 4
  prefs.volume ??= 65
  bind()
  showTakes(!narrow.matches && prefs.takes === true)
  $('kinds').inert = $('instrument').inert = false
  $('settings-button').disabled = false
  $('live').disabled = false
  const last = library.find(prefs.current) || library.items[0]
  if (last) {
    try {
      await recall(last, false)
      if (current) return
    } catch (e) {
      notify(e.message)
    }
  }
  activate(scene(starter('kick')), false)
}
start().catch((error) => {
  $('loading').textContent = 'Couldn’t connect to Drumform.'
  notify(error.message, () => location.reload(), 0)
})
