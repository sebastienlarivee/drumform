export const names = {
  attack: 'Attack',
  body: 'Body',
  decay: 'Decay',
  crest: 'Crest',
  pitch: 'Low peak',
  width: 'Width',
  bass: 'Bass',
  low_mid: 'Low mids',
  upper_mid: 'High mids',
  air: 'Air',
  ring: 'Ring',
  resonance: 'Resonance',
}
const help = {
  attack: 'Attack marks 10% of energy. The dotted line is your target. Turn down for a faster strike.',
  body: 'Body marks 50% of energy. Its dotted target must stay between Attack and Decay.',
  decay: 'Decay marks 95% of energy. Move its dotted target later for a longer tail.',
  crest: 'Peak relative to average level. Turn up for a more prominent transient, down for a denser sound.',
  pitch: 'Guide the strongest low frequency during synthesis. For exact transposition use Tune.',
  width: 'Side energy as a percentage of the hit. Turn all the way down to render a mono file.',
  bass: 'Guide the amount of low-end weight. Zero is typical for this instrument.',
  low_mid: 'Guide the lower midrange. Add warmth or hollow out the body.',
  upper_mid: 'Guide the upper midrange. Higher values can add bite and presence.',
  air: 'Guide the high-frequency balance. Turn up for a brighter top end.',
  ring: 'Control the prominence of narrow peaks around 8–16 kHz. Higher values can sound more metallic.',
  resonance: 'Guide narrow peaks around 1–8 kHz. Increase to emphasize distinct ringing tones.',
}
const times = ['attack', 'body', 'decay']
const bands = ['bass', 'low_mid', 'upper_mid', 'air']
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
export const round = (n, digits = 2) => Number(n.toFixed(digits))
export const signed = (n, digits = 2) => (n > 0 ? '+' : '') + round(n, digits)

function linear(min, max, step = 0.01) {
  return { min, max, step, fromDisplay: (v) => v, toDisplay: (v) => v }
}

function scaled([center, spread, lo = -3, hi = 3]) {
  return {
    min: lo,
    max: hi,
    step: 0.01,
    fromDisplay: (v) => (Math.log2(Math.max(0.001, v)) - center) / spread,
    toDisplay: (v) => 2 ** (center + spread * v),
  }
}

export function specification(name, fine, state, proposal, width) {
  const title = names[name]
  if (fine) {
    const isTime = times.includes(name)
    const group = isTime ? 'timing' : 'tone'
    const val = state[group][name] ?? 0
    return {
      ...(isTime ? linear(-50, 100, 1) : linear(-12, 12, 0.1)),
      title,
      val,
      manual: val !== 0,
      unit: isTime ? '%' : 'dB',
      text: signed(val, 1),
      help: isTime
        ? 'Shift the ' +
          title.toLowerCase() +
          ' landmark on the rendered hit. The dotted target moves earlier with negative values.'
        : 'Adjust ' + title.toLowerCase() + ' on the rendered hit in dB, before tuning.',
    }
  }
  if (name === 'width') {
    return {
      ...linear(0, 0.4, 0.001),
      title,
      val: state.width,
      manual: state.width !== width,
      unit: '%',
      text: String(round(state.width * 100, 1)),
      toDisplay: (v) => v * 100,
      fromDisplay: (v) => v / 100,
      help: help.width,
    }
  }
  if (name === 'pitch' && state.hz != null) {
    return {
      ...linear(32, 146, 1),
      title: 'Target',
      val: state.hz,
      manual: true,
      unit: 'Hz',
      text: String(round(state.hz, 1)),
      help: 'Approximate bass frequency for kicks. Double-click to return to Low peak and enable Tune.',
    }
  }
  const manual = Object.hasOwn(state.knobs, name)
  const val = state.knobs[name] ?? state.frozen?.[name] ?? proposal.inputs[name]
  const scale = proposal.measures[name] || (name === 'pitch' ? proposal.peak : null)
  const spec = scale ? scaled(scale) : linear(-3, 3)
  const text = scale ? String(round(spec.toDisplay(val), 1)) : signed(val)
  return {
    ...spec,
    title,
    val,
    text,
    manual,
    unit: scale ? (name === 'pitch' ? 'Hz' : 'ms') : '',
    help: help[name],
  }
}

export function changeControl(state, proposal, name, fine, value, initialWidth) {
  const spec = specification(name, fine, state, proposal, initialWidth)
  const reset = value == null
  value = clamp(value, spec.min, spec.max)
  if (fine) {
    const isTime = times.includes(name)
    const target = state[isTime ? 'timing' : 'tone']
    const result = round(value, isTime ? 0 : 1)
    if (reset || result === 0) delete target[name]
    else target[name] = result
  } else if (name === 'width') {
    state.width = reset ? initialWidth : value < 0.0015 ? 0 : Math.max(0.003, round(value, 3))
  } else if (name === 'pitch' && state.hz != null) {
    state.hz = reset ? null : round(value, 1)
  } else if (reset) {
    delete state.knobs[name]
    if (state.frozen && times.includes(name)) {
      // An edited neighbour can cross the original frozen value. Restoring
      // this one must still leave a physically ordered set of landmarks.
      const ordered = orderedValue(name, state.frozen[name], state, proposal)
      if (ordered !== state.frozen[name]) state.knobs[name] = ordered
    }
  } else if (times.includes(name)) {
    state.knobs[name] = orderedValue(name, value, state, proposal)
  } else {
    state.knobs[name] = round(value, 4)
  }
}

// The engine can move unlocked neighbours to keep times ordered. Enforce
// ordering here only against the neighbours it cannot move.
function orderedValue(name, value, state, proposal) {
  const [c, s, min, max] = proposal.measures[name]
  let lo = min,
    hi = max
  for (const other of times) {
    const v = state.knobs[other] ?? state.frozen?.[other]
    if (name === other || v == null) continue
    const [mu, sd] = proposal.measures[other]
    const limit = (mu + sd * v - c) / s
    if (times.indexOf(other) < times.indexOf(name)) lo = Math.max(lo, limit)
    else hi = Math.min(hi, limit)
  }
  return clamp(value, lo, hi)
}

// A 270 degree sweep, with a long centre mark and a major tick every 45 degrees.
// Neither the colour nor the length of any tick depends on the knob value.
const ticks = Array.from({ length: 19 }, (_, i) => {
  const angle = i * 15 - 135
  const length = angle === 0 ? 3.65 : angle % 45 === 0 ? 2.7 : 1.7
  const type = angle === 0 ? 'centre' : angle % 45 === 0 ? 'major' : 'minor'
  return `<path class="${type}" d="M42 -.25v-${length}" transform="rotate(${angle} 42 40)"/>`
}).join('')

const dialSVG = `<svg viewBox="0 0 84 78" aria-hidden="true">
  <g class="ticks">${ticks}</g>
  <path class="track" d="M15.48 66.52a37.5 37.5 0 1 1 53.04 0"/>
  <path class="level" d="M15.48 66.52a37.5 37.5 0 1 1 53.04 0" pathLength="100"/>
  <circle class="needle" cx="42" cy="2.5" r="2.8"/>
</svg>`

export class DialBank {
  constructor(actions) {
    this.actions = actions
    this.dials = []
    const build = (id, keys, fine) => {
      for (const name of keys) {
        const root = document.createElement('div')
        root.className = 'dial'
        root.dataset.key = name
        root.innerHTML = `<div class="dial-caption"><span class="dial-label"></span><button class="dial-lock" type="button" aria-pressed="false"><svg class="ico" aria-hidden="true"><use href="#i-unlock"/></svg></button></div>
          <div class="rotary" role="slider" aria-orientation="vertical" tabindex="0">${dialSVG}</div>
          <label class="reading"><input type="text" inputmode="decimal" autocomplete="off" maxlength="12" spellcheck="false"><span></span></label>`
        const dial = {
          name,
          fine,
          root,
          rotary: root.querySelector('.rotary'),
          label: root.querySelector('.dial-label'),
          lock: root.querySelector('.dial-lock'),
          reading: root.querySelector('input'),
          unit: root.querySelector('.reading span'),
          needle: root.querySelector('.needle'),
          level: root.querySelector('.level'),
        }
        document.getElementById(id).append(root)
        this.dials.push(dial)
        this.bind(dial)
      }
    }
    build('bank', Object.keys(names), false)
    build('timing', times, true)
    build('tone', bands, true)
  }

  sync(state, proposal, initialWidth, locks) {
    for (const dial of this.dials) {
      const { name, fine, root, rotary, label, reading, unit, needle, level } = dial
      const spec = (dial.spec = specification(name, fine, state, proposal, initialWidth))
      const t = clamp((spec.val - spec.min) / (spec.max - spec.min), 0, 1)
      root.classList.toggle('manual', spec.manual)
      root.dataset.help = spec.help
      label.textContent = spec.title
      unit.textContent = spec.unit
      if (document.activeElement !== reading) {
        reading.value = spec.text
        reading.style.width = `${Math.max(3.5, spec.text.length + 0.5)}ch`
      }
      const labelText = (fine ? 'Fine ' : '') + spec.title
      reading.setAttribute('aria-label', labelText + ' value')
      const held = locks[fine ? 'fine' : 'sound'].includes(name)
      dial.lock.setAttribute('aria-label', 'Lock ' + labelText)
      dial.lock.setAttribute('aria-pressed', String(held))
      dial.lock.querySelector('use').setAttribute('href', held ? '#i-lock' : '#i-unlock')
      dial.lock.dataset.help = held
        ? labelText + ' stays at your last value on New take. Click to release it.'
        : 'Lock ' + labelText + ' to carry its value to new takes. You can still edit it.'
      for (const [key, v] of Object.entries({
        label: labelText,
        valuemin: spec.toDisplay(spec.min),
        valuemax: spec.toDisplay(spec.max),
        valuenow: spec.toDisplay(spec.val),
        valuetext: spec.text + ' ' + spec.unit,
      })) {
        rotary.setAttribute('aria-' + key, v)
      }
      needle.setAttribute('transform', `rotate(${270 * t - 135} 42 40)`)
      level.setAttribute('stroke-dasharray', `${100 * t} 100`)
    }
  }

  bind(dial) {
    const { name, fine, root, rotary, reading } = dial
    const actions = this.actions
    dial.lock.onclick = () => actions.lock(fine, name)
    let drag = null
    const edit = (value, mode) => actions.edit(name, fine, value, mode)
    rotary.onpointerdown = (e) => {
      if (e.button !== 0 || drag || !dial.spec || !actions.ready()) return
      e.preventDefault()
      if (document.activeElement instanceof HTMLInputElement) document.activeElement.blur()
      rotary.focus({ preventScroll: true })
      rotary.setPointerCapture(e.pointerId)
      drag = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        value: dial.spec.val,
        changed: false,
        centre: e.currentTarget === reading.parentElement,
      }
      root.classList.add('moving')
      actions.gesture(root)
    }
    // The readout occupies the middle of the dial. A drag here turns it
    // like the rim. A click with no movement selects the number for typing.
    reading.parentElement.onpointerdown = (e) => {
      if (document.activeElement !== reading) rotary.onpointerdown(e)
    }
    rotary.onpointermove = (e) => {
      if (drag?.id !== e.pointerId) return
      const delta = drag.y - e.clientY + (e.clientX - drag.x) * 0.55
      if (!drag.changed && Math.abs(delta) < 2) return
      drag.changed = true
      const { min, max } = dial.spec
      drag.x = e.clientX
      drag.y = e.clientY
      drag.value = clamp(drag.value + (delta * (max - min)) / (e.shiftKey ? 1550 : 205), min, max)
      edit(drag.value, 'move')
    }
    const release = (e) => {
      if (drag?.id !== e.pointerId) return
      const edited = drag.changed
      const typeValue = drag.centre && !edited && e.type === 'pointerup'
      drag = null
      root.classList.remove('moving')
      actions.release(edited)
      if (typeValue) reading.focus({ preventScroll: true })
    }
    rotary.onpointerup = rotary.onpointercancel = rotary.onlostpointercapture = release
    rotary.ondblclick = (e) => {
      e.preventDefault()
      if (actions.ready()) edit(null, 'commit')
    }
    rotary.onkeydown = (e) => {
      if (!dial.spec || !actions.ready()) return
      const { min, max, val, step } = dial.spec
      const by = Math.max(step, (max - min) / (e.shiftKey ? 1000 : 100))
      const values = {
        ArrowDown: val - by,
        ArrowLeft: val - by,
        ArrowUp: val + by,
        ArrowRight: val + by,
        Home: min,
        End: max,
        Backspace: null,
        Delete: null,
      }
      if (!Object.hasOwn(values, e.key)) return
      e.preventDefault()
      edit(values[e.key], 'repeat')
    }
    reading.onfocus = () => {
      reading.style.width = '6.5ch'
      reading.select()
    }
    reading.onpointerup = (e) => {
      if (reading.selectionStart === reading.selectionEnd) reading.select()
      e.preventDefault()
    }
    reading.onkeydown = (e) => {
      if (e.key === 'Enter' || e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        if (e.key === 'Escape') reading.value = dial.spec.text
        reading.blur()
      }
    }
    reading.onblur = () => {
      const raw = reading.value.trim().replace(',', '.')
      if (actions.ready() && raw !== dial.spec.text) {
        if (!raw) edit(null, 'commit')
        else if (Number.isFinite(Number(raw))) edit(dial.spec.fromDisplay(Number(raw)), 'commit')
        else actions.notice('Enter a number, or double-click the dial to reset.')
      }
      reading.value = dial.spec.text
      reading.style.width = `${Math.max(3.5, reading.value.length + 0.5)}ch`
    }
  }
}
