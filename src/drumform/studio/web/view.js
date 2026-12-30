import { drawThumbnail } from './audio.js'
import { names, signed, round } from './controls.js'
export const $ = (id) => document.getElementById(id)
export const pressed = (node, yes) => node.setAttribute('aria-pressed', Boolean(yes))
export const label = (node, text) => node.setAttribute('aria-label', text)
export const on = (id, fn) => {
  $(id).onclick = fn
}
export function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  const use = document.createElementNS(svg.namespaceURI, 'use')
  svg.setAttribute('class', 'ico')
  svg.setAttribute('aria-hidden', 'true')
  use.setAttribute('href', '#i-' + name)
  svg.append(use)
  return svg
}
export const kinds = {
  kick: 'Kick',
  snare: 'Snare',
  clap: 'Clap',
  hat: 'Hi-hat',
  cymbal: 'Cymbal',
  perc: 'Perc',
}
export const ideas = {
  kick: [
    'Deep round house kick',
    'Hard clipped trap knock',
    'Soft vintage drum machine',
    'Industrial techno, warehouse rumble',
    'Dry beater on an acoustic kick',
  ],
  snare: [
    'Crisp funk backbeat',
    'Dusty boom bap vinyl',
    'Bright 80s gated snare',
    'Tight acoustic piccolo snare',
    'Crunchy digital trap snare',
  ],
  clap: [
    'Loose crowd claps in a room',
    'Short 909 clap',
    'Layered trap clap',
    'Bright disco handclap',
    'Dark dub clap with space',
  ],
  hat: [
    'Tight closed 808 hat',
    'Open disco hat',
    'Thin lo-fi tick',
    'Bright acoustic hi-hat',
    'Metallic trap hat',
  ],
  cymbal: [
    'Long shimmering crash',
    'Short splash',
    'Dry jazz ride bell',
    'Wide dark wash',
    'Noisy industrial cymbal',
  ],
  perc: ['Warm low conga', 'Dry rimshot', 'Wooden block', 'Bright cowbell', 'Rattling shaker'],
}
const detailHelp = {
  plain: 'Base render with no extra high-frequency detail pass.',
  micro:
    'Shapes very short bursts of high frequencies around the strike using a predicted envelope. Often subtle.',
  needle:
    'A learned attack pass adds detail to the high frequencies near the strike. Most of the low end and tail stay the same.',
  bridge: 'An alternative high-frequency texture for noisy, sustained hits. Compare the grain of the decay.',
  filament:
    'A high-frequency finish for fine metallic detail in the tail. Compare it with Bridge on long hits.',
  lens: 'An alternative high-frequency finish. Listen to how the upper harmonics sit against the rest of the hit.',
}
const defaultHelp =
  'Space plays the hit. Drag a dial to edit, double-click to reset, or click a value to type.'
let locked = null
function help(node) {
  const entry = (locked || node)?.closest?.('[data-help]')
  if ($('preferences').open) {
    $('setting-help').textContent =
      entry?.dataset.help ||
      ($('live').getAttribute('aria-pressed') === 'true'
        ? 'Live previews sound changes automatically.'
        : 'Use Apply & play to hear your edits with Live off.')
    return
  }
  $('help').textContent = entry?.dataset.help || defaultHelp
}
export function holdHelp(node) {
  locked = node
  help(node || document.activeElement)
}
export function setSlider(input, value, center = Number(input.min)) {
  input.value = value
  const pct = (v) => ((v - Number(input.min)) / (input.max - input.min)) * 100
  input.style.setProperty('--from', Math.min(pct(center), pct(value)) + '%')
  input.style.setProperty('--to', Math.max(pct(center), pct(value)) + '%')
}

let timer
export function notify(message, retry = null, delay = 5500) {
  clearTimeout(timer)
  const notice = $('notice')
  if ($('preferences').open) {
    $('setting-help').textContent = message
    if (delay) timer = setTimeout(() => help(), delay)
    return
  }
  $('retry').hidden = !retry
  $('retry').onclick = () => {
    notice.hidden = true
    retry?.()
  }
  notice.querySelector('span').textContent = message
  notice.hidden = !message
  if (delay)
    timer = setTimeout(() => {
      notice.hidden = true
    }, delay)
}

const menus = { 'ideas-button': 'ideas', 'library-menu': 'take-options' }
export function closeMenus() {
  let closed = false
  for (const [id, name] of Object.entries(menus)) {
    if (!$(name).hidden) closed = true
    $(name).hidden = true
    $(id).setAttribute('aria-expanded', 'false')
  }
  return closed
}
export function showIdeas(kind, choose) {
  $('ideas').replaceChildren(
    ...ideas[kind].map((idea) => {
      const item = document.createElement('button')
      item.textContent = idea
      item.dataset.help = 'Use this phrase with your current seed.'
      item.onclick = () => {
        closeMenus()
        choose(idea)
      }
      return item
    })
  )
}
export function initUI(select) {
  document.querySelectorAll('[data-icon]').forEach((btn) => btn.prepend(icon(btn.dataset.icon)))
  for (const [key, name] of Object.entries(kinds)) {
    const button = document.createElement('button')
    button.type = 'button'
    button.id = 'kind-' + key
    button.append(icon(key), name)
    button.dataset.help =
      'Switch to ' + name + ' and recall its most recent settings. Each instrument remembers its own sound.'
    button.onclick = () => select(key)
    $('kinds').append(button)
  }
  for (const [id, name] of Object.entries(menus)) {
    on(id, () => {
      const show = $(name).hidden
      closeMenus()
      $(name).hidden = !show
      $(id).setAttribute('aria-expanded', show)
    })
  }
  document.addEventListener('pointerdown', (e) => {
    if (!e.target.closest('.menu,[aria-expanded]')) closeMenus()
  })
  document.querySelectorAll('dialog').forEach((dialog) => {
    dialog.querySelectorAll('.close').forEach((button) => (button.onclick = () => dialog.close()))
    dialog.onclose = () => help()
    dialog.onclick = (e) => {
      if (e.target !== dialog) return
      const b = dialog.getBoundingClientRect()
      if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)
        dialog.close()
    }
  })
  on('dismiss', () => {
    $('notice').hidden = true
  })
  document.addEventListener('pointerover', (e) => help(e.target))
  document.addEventListener('focusin', (e) => help(e.target))
  document.addEventListener('focusout', (e) => help(e.relatedTarget))
  document.addEventListener('pointerout', (e) => {
    if (!e.relatedTarget) help()
  })
  help()
}

function option(value, text) {
  return new Option(text, value)
}
function selectOptions(el, options, current) {
  const key = JSON.stringify(options)
  if (key !== el.dataset.items) {
    el.replaceChildren(...options.map((pair) => option(...pair)))
    el.dataset.items = key
  }
  el.value = current
}

export function paintSettings(config, state, kit, hit) {
  const kind = state.instrument
  const kitOptions = [
    ['', 'Drumform v1'],
    ...config.kits.filter((item) => item.instrument === kind).map((item) => [item.id, item.name]),
  ]
  $('model-title').textContent = kinds[kind] + ' · Sound'
  selectOptions($('kit'), kitOptions, kit || '')
  $('kit-info').textContent = kit
    ? 'This custom kit is active for ' + kinds[kind] + '.'
    : 'The base model or a fine-tuned kit for this instrument.'
  $('detail-name').textContent = ['hat', 'cymbal'].includes(kind) ? 'Texture' : 'Attack style'
  selectOptions(
    $('detail'),
    config.details[kind].map((s, i) => [s, s[0].toUpperCase() + s.slice(1) + (i === 0 ? ' (default)' : '')]),
    state.detail
  )
  $('detail-info').textContent = detailHelp[state.detail]
  $('cymbal-options').hidden = kind !== 'cymbal'
  $('tail').value = state.tail
  $('dips').checked = state.dips
  $('dips-label').hidden = !['filament', 'bridge'].includes(state.detail)
  $('kick-options').hidden = kind !== 'kick'
  $('target').checked = state.hz != null
  $('hz').disabled = state.hz == null
  if (document.activeElement !== $('hz')) $('hz').value = state.hz ?? ''
  $('own-style').checked = state.styleSeed != null
  $('own-style').disabled = !!kit
  if (document.activeElement !== $('style-seed')) $('style-seed').value = state.styleSeed ?? ''
  $('style-seed').disabled = $('roll-style').disabled = state.styleSeed == null
  const info = hit?.interpretation
  const cues = [...new Set(info?.cues?.map((cue) => cue.name) || [])]
  $('prompt-info').textContent = !hit
    ? 'Apply edits to see the new measurements.'
    : (cues.length ? 'Style cues include ' + cues.join(', ') + '. ' : '') +
      'Measured on the rendered audio. Results can differ from the knob targets.'
  $('measurements').replaceChildren()
  if (!hit) return
  for (const [key, title] of Object.entries(names)) {
    const n = hit.measured[key]
    const p = document.createElement('p')
    const value = document.createElement('span')
    value.textContent =
      typeof n !== 'number'
        ? '—'
        : key === 'width'
          ? round(n * 100, 1) + '%'
          : ['attack', 'body', 'decay'].includes(key)
            ? round(n, 1) + ' ms'
            : key === 'pitch'
              ? round(n, 1) + ' Hz'
              : signed(n)
    p.append(title, value)
    $('measurements').append(p)
  }
}

// Build text nodes separately. Prompts, filenames and adapter names are user data.
export function paintLibrary(items, current, onlyStarred, actions) {
  const list = $('list')
  const visible = items.filter((item) => !onlyStarred || item.star)
  const oldTop = list.scrollTop
  const focused = document.activeElement?.closest('.take')
  const focusIndex = focused ? Array.from(focused.children).indexOf(document.activeElement) : -1
  pressed($('stars-only'), onlyStarred)
  $('count').textContent = visible.length
  list.replaceChildren()
  $('clear-history').disabled = !items.some((item) => !item.star && item.id !== current)
  $('library-note').textContent = onlyStarred
    ? 'Star a version to keep it here. Clear the star filter to see recent takes.'
    : 'Edits update one take. Star it to keep that version. The last 32 and all stars stay here.'
  if (!visible.length) {
    const p = document.createElement('p')
    p.className = 'empty'
    p.textContent = onlyStarred ? 'No starred takes yet.' : 'New sounds will appear here.'
    list.append(p)
  }
  for (const item of visible) {
    const row = document.createElement('div')
    const active = current === item.id
    row.className = 'take' + (active ? ' current' : '')
    row.dataset.id = item.id
    const title = kinds[item.kind] + ' ' + String(item.serial).padStart(2, '0')
    const listen = document.createElement('button')
    const mini = document.createElement('canvas')
    listen.className = 'listen'
    label(listen, 'Preview ' + title)
    listen.append(mini, icon('play'))
    listen.dataset.help = 'Audition ' + title + ' without changing the current controls.'
    listen.onclick = () => actions.preview(item)
    const recall = document.createElement('button')
    recall.className = 'recall'
    recall.setAttribute('aria-current', active)
    const name = document.createElement('span')
    name.className = 'take-title'
    name.textContent = title
    const phrase = document.createElement('span')
    phrase.className = 'take-note'
    phrase.textContent =
      (actions.drafts.has(item.id) && !active ? 'Edited · ' : '') + (item.prompt || 'Seed ' + item.seed)
    recall.append(name, phrase)
    recall.dataset.help =
      'Recall ' +
      title +
      ' with seed ' +
      item.seed +
      '.' +
      (item.prompt ? ' ' + item.prompt.slice(0, 56) : '')
    recall.onclick = () => actions.recall(item)
    const star = document.createElement('button')
    star.className = 'icon star'
    star.append(icon('star'))
    label(star, 'Star ' + title)
    pressed(star, item.star)
    star.dataset.help = item.star
      ? 'Remove this star. Unstarred takes can age out of recent history.'
      : 'Protect this version in your local library.'
    star.onclick = () => actions.star(item.id)
    row.append(listen, recall, star)
    list.append(row)
    drawThumbnail(mini, item.mini, active)
    if (focused?.dataset.id === item.id && focusIndex >= 0)
      row.children[focusIndex]?.focus({ preventScroll: true })
  }
  list.scrollTop = oldTop
}
