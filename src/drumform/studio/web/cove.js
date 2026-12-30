// Parallel edges follow the normal to a shared curve. Offsetting only
// horizontally would pinch the gap in the steep part of the transition.
const gutter = 8
export function edgePoint(mid, tilt, height, r, gap, t) {
  const s = t * t * (3 - 2 * t),
    h = height - 2 * r
  const x = mid + tilt * (1 - 2 * s),
    y = r + t * h
  const slope = (-12 * tilt * t * (1 - t)) / h
  const offset = gap / Math.sqrt(1 + slope * slope)
  return [+(x + offset).toFixed(3), +(y - offset * slope).toFixed(3)]
}
function shape(x1, x2, height, left, right, rad, cls = '') {
  const r = Math.min(height * 0.32, rad)
  const side = (mid, tilt, sign) => {
    const count = tilt === 0 ? 1 : 36
    const result = []
    for (let j = 0; j <= count; j++) {
      result.push(edgePoint(mid, tilt, height, r, tilt ? (sign * gutter) / 2 : 0, j / count))
    }
    return result
  }
  const A = side(x1, left, 1),
    B = side(x2, right, -1)
  const first = A[0][0],
    last = B[0][0],
    bottomA = A[A.length - 1][0],
    bottomB = B[B.length - 1][0]
  const p = ['M', first + r, 0, 'H', last - r, 'Q', last, 0, ...B[0]]
  for (let j = 1; j < B.length; j++) p.push('L', ...B[j])
  p.push(
    'Q',
    bottomB,
    height,
    bottomB - r,
    height,
    'H',
    bottomA + r,
    'Q',
    bottomA,
    height,
    ...A[A.length - 1]
  )
  for (let j = A.length - 2; j >= 0; j--) p.push('L', ...A[j])
  p.push('Q', first, 0, first + r, 0, 'Z')
  return '<path class="' + cls + '" d="' + p.join(' ') + '"/>'
}

function surface(root, fn, ...follow) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('class', 'forms')
  svg.setAttribute('aria-hidden', 'true')
  root.append(svg)
  const draw = () => {
    const { width, height } = root.getBoundingClientRect()
    if (width && height) svg.innerHTML = fn(width, height)
  }
  const obs = new ResizeObserver(draw)
  for (const el of [root, ...follow]) obs.observe(el)
  draw()
}

// Keep equal spacing within each group. The second row splits after Air.
export function dialRow(width, height, split) {
  const extra = Math.min((0.105 * width) / 6, height * 0.32, 46)
  const pitch = (width - 2 * extra) / 6
  const margin = (pitch + extra) / 2
  const centres = Array.from({ length: 6 }, (_, i) => margin + pitch * i + (i >= split ? extra : 0))
  return { centres, divider: (centres[split - 1] + centres[split]) / 2 }
}

export function mountCove() {
  const bank = document.querySelector('#bank')
  const dials = [...bank.querySelectorAll('.dial')]
  surface(bank, (width, height) => {
    const rowHeight = (height - gutter) / 2
    if (rowHeight <= 0) return ''
    const tilt = Math.min(width * 0.014, rowHeight * 0.12, 18.5)
    const rows = [3, 4].map((split) => dialRow(width, rowHeight, split))
    const left = bank.getBoundingClientRect().left
    const positions = dials.map((d) => d.getBoundingClientRect())
    dials.forEach((dial, i) => {
      const rect = positions[i]
      const target = rows[Math.floor(i / 6)].centres[i % 6]
      dial.style.setProperty('--nudge', target - rect.x + left - rect.width * 0.5 + 'px')
    })
    return rows
      .map(({ divider }, i) => {
        const panels =
          shape(0, divider, rowHeight, 0, tilt, 13) + shape(divider, width, rowHeight, tilt, 0, 13)
        return `<g transform="translate(0 ${i * (rowHeight + gutter)})">${panels}</g>`
      })
      .join('')
  })

  const row = document.querySelector('.prompt-row')
  const next = document.querySelector('#new')
  const apply = document.querySelector('#apply')
  surface(
    row,
    (width, height) => {
      const offset = row.getBoundingClientRect().left + gutter / 2
      const trigger = next.getBoundingClientRect().x - offset
      const rect = apply.getBoundingClientRect()
      const middle = rect.width ? rect.x - offset : trigger
      const radius = Math.min(height * 0.18, 8.4),
        tilt = height * 0.165
      return (
        shape(0, middle, height, 0, tilt, radius, 'pocket') +
        (rect.width ? shape(middle, trigger, height, tilt, tilt, radius, 'alt') : '') +
        shape(trigger, width, height, tilt, 0, radius, 'trigger')
      )
    },
    next,
    apply
  )
  for (const el of document.querySelectorAll('.kinds button')) {
    surface(el, (w, h) => shape(0, w, h, h * 0.098, h * 0.098, Math.min(6, h * 0.18)))
  }
}
