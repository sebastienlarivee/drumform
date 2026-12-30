const LIMIT = 32
const PREFS = 'drumform.preferences.1'
export function preferences() {
  try {
    return JSON.parse(localStorage.getItem(PREFS)) || {}
  } catch {
    return {}
  }
}
export function remember(prefs) {
  try {
    localStorage.setItem(PREFS, JSON.stringify(prefs))
  } catch {
    /* Private browsing */
  }
}

const request = (req) =>
  new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })

export function prune(items, current, alternate) {
  let count = 0
  return items
    .filter((item) => !item.star && ++count > LIMIT && item.id !== current && item.id !== alternate)
    .map((item) => item.id)
}

// Keep the history index small. Fetch PCM only for the take being auditioned.
export class Library {
  constructor(warn) {
    this.warn = warn
    this.items = []
    this.memory = new Map()
    this.db = null
  }
  unavailable() {
    if (!this.failed) this.warn('Local history is unavailable. Save important takes as WAVs before closing.')
    this.failed = true
  }
  async open() {
    try {
      const req = indexedDB.open('drumform-studio-v1', 1)
      req.onupgradeneeded = () => {
        req.result.createObjectStore('index', { keyPath: 'id' })
        req.result.createObjectStore('audio')
      }
      this.db = await request(req)
      this.db.onversionchange = () => this.db.close()
      const tx = this.db.transaction('index')
      this.items = (await request(tx.objectStore('index').getAll())).sort((a, b) => b.updated - a.updated)
    } catch {
      this.unavailable()
    }
  }
  find(id) {
    return this.items.find((item) => item.id === id)
  }
  async read(id) {
    const hit = this.memory.get(id)
    if (hit) return hit
    if (this.db) {
      try {
        const tx = this.db.transaction('audio')
        const data = await request(tx.objectStore('audio').get(id))
        if (data) return data
      } catch {
        this.unavailable()
      }
    }
    throw Error('Take unavailable. Try opening its exported WAV.')
  }
  write(item, data, remove = []) {
    if (data) this.memory.set(item.id, data)
    if (remove.length) {
      const removed = new Set(remove)
      this.items = this.items.filter((v) => !removed.has(v.id))
      for (const id of remove) this.memory.delete(id)
    }
    if (!this.db) return
    try {
      const tx = this.db.transaction(['index', 'audio'], 'readwrite')
      const index = tx.objectStore('index')
      const store = tx.objectStore('audio')
      if (item) index.put(item)
      if (data) store.put(data, item.id)
      for (const id of remove) {
        index.delete(id)
        store.delete(id)
      }
      tx.oncomplete = () => {
        if (data && this.memory.get(item.id) === data) this.memory.delete(item.id)
      }
      tx.onabort = () => this.unavailable()
      // Submit this batch now, even if the window closes on the next click.
      tx.commit?.()
    } catch {
      this.unavailable()
    }
  }
  updateLocks(id, locks) {
    const item = this.find(id)
    if (!item || JSON.stringify(item.locks) === JSON.stringify(locks)) return
    item.locks = locks
    this.write(item, null)
  }
  put(id, hit, mini, locks, current = id, alternate = null) {
    const prev = this.find(id)
    const s = hit.settings
    const serial =
      prev?.serial ??
      Math.max(0, ...this.items.filter((v) => v.kind === s.instrument).map((v) => v.serial)) + 1
    const item = {
      id,
      serial,
      locks,
      kind: s.instrument,
      prompt: s.prompt,
      seed: s.seed,
      model: hit.model,
      digest: hit.digest,
      star: prev?.star || false,
      updated: Date.now(),
      mini,
    }
    this.items = [item, ...this.items.filter((v) => v.id !== id)]
    this.write(item, hit, prune(this.items, current, alternate))
  }
  toggle(id, current, alternate) {
    const item = this.find(id)
    if (!item) return
    item.star = !item.star
    this.write(item, null, prune(this.items, current, alternate))
  }
  clear(current, alternate) {
    this.write(
      null,
      null,
      this.items.filter((v) => !v.star && v.id !== current && v.id !== alternate).map((v) => v.id)
    )
  }
}
