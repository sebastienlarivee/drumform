// One inference request at a time. New edits replace the waiting request.
// An in-flight result can be heard during the same gesture, but only the
// latest revision is allowed to update the recipe or take history.
export class RenderQueue {
  constructor({ send, accept, reject, clock = () => performance.now() }) {
    this.send = send
    this.accept = accept
    this.reject = reject
    this.clock = clock
    this.lastStart = -Infinity
    this.version = 0
  }
  invalidate() {
    ++this.version
    this.next = null
    clearTimeout(this.timer)
  }
  schedule(job, wait = 0, period = 0) {
    const due = Math.max(this.clock() + wait, this.lastStart + period)
    this.next = { ...job, version: this.version, due }
    this.flush()
  }
  flush() {
    clearTimeout(this.timer)
    if (this.running || !this.next) return
    const remaining = this.next.due - this.clock()
    if (remaining > 1) {
      this.timer = setTimeout(() => this.flush(), remaining)
      return
    }
    const job = (this.running = this.next)
    this.next = null
    this.lastStart = this.clock()
    this.run(job)
  }
  async run(job) {
    try {
      const result = await this.send(job)
      this.accept(job, result, job.version === this.version)
    } catch (error) {
      if (job.version === this.version) this.reject(job, error)
    } finally {
      this.running = null
      this.flush()
    }
  }
  get current() {
    if (this.next) return this.next
    return this.running?.version === this.version ? this.running : null
  }
}

// A cheap final-stage edit may complete almost immediately. Gate playback
// separately from inference and keep the last hit, even at the end of a drag.
export class Auditions {
  constructor(play) {
    this.play = play
    this.last = -Infinity
  }
  cancel() {
    clearTimeout(this.timer)
    this.timer = null
  }
  trigger(sound, period = 0) {
    this.cancel()
    const wait = this.last + period - performance.now()
    const play = () => {
      this.timer = null
      this.last = performance.now()
      this.play(sound)
    }
    if (wait > 0) this.timer = setTimeout(play, wait)
    else play()
  }
}
