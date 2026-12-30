// The web page never opens an inbound listener. A single opted-in window
// waits for an editor command and supplies the result on its next poll.
export function editorLink({ toggle, status, prefs, remember, execute }) {
  const windowId = crypto.randomUUID()
  let running
  const send = (op, reply, signal) =>
    fetch('/api/editor', {
      method: 'POST',
      cache: 'no-store',
      keepalive: op === 'detach',
      signal,
      headers: { 'Content-Type': 'application/json', 'X-Drumform': 'studio-v1' },
      body: JSON.stringify({ op, window: windowId, reply }),
    })
  const detach = () => {
    if (!running) return
    running.abort()
    running = null
    send('detach').catch(() => {})
  }
  const stop = (message) => {
    detach()
    status.textContent = message
  }
  async function run() {
    if (!prefs.agents || running) return
    const controller = (running = new AbortController())
    const { signal } = controller
    let reply
    status.textContent = 'Sharing this window with local agents.'
    try {
      while (!signal.aborted) {
        const response = await send('poll', reply, signal)
        const request = await response.json()
        if (signal.aborted) return
        if (request.error || request.closed || !response.ok) {
          throw Error(request.error || 'Studio disconnected. Turn access on again to reconnect.')
        }
        reply = undefined
        if (!request.id) continue
        const active = () => !signal.aborted && Date.now() < request.expires
        try {
          const result = await execute(request.data, active)
          reply = { id: request.id, result }
        } catch (error) {
          reply = {
            id: request.id,
            error: String(error.message || 'Check the requested operation.').slice(0, 220),
          }
        }
      }
    } catch (error) {
      if (signal.aborted) return
      toggle.checked = prefs.agents = false
      remember(prefs)
      stop(error.message)
    }
  }
  toggle.checked = !!prefs.agents
  toggle.onchange = () => {
    prefs.agents = toggle.checked
    remember(prefs)
    if (prefs.agents) run()
    else stop('Local agents cannot see this window.')
  }
  window.addEventListener('pagehide', detach)
  window.addEventListener('pageshow', run)
  run()
}
