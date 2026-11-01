/**
 * Fixed-capacity time-windowed sample ring. Backed by two preallocated
 * Float64Arrays and a running sum, so `push`/`evict` never allocate and
 * `mean` is O(1). Used for both the latency monitor and the FPS counter.
 */
export class RollingWindow {
  private readonly times: Float64Array
  private readonly values: Float64Array
  private readonly windowMs: number
  private readonly capacity: number
  private head = 0 // index of the oldest sample
  private size = 0
  private total = 0

  public constructor(windowMs: number, capacity = 512) {
    this.windowMs = windowMs
    this.capacity = capacity
    this.times = new Float64Array(capacity)
    this.values = new Float64Array(capacity)
  }

  public push(now: number, value: number): void {
    this.evict(now)
    if (this.size === this.capacity) {
      this.dropOldest() // burst beyond capacity: keep the newest samples
    }
    const tail = (this.head + this.size) % this.capacity
    this.times[tail] = now
    this.values[tail] = value
    this.size += 1
    this.total += value
  }

  /** Drops samples that fell out of the window as of `now`. */
  public evict(now: number): void {
    const cutoff = now - this.windowMs
    while (this.size > 0 && this.times[this.head] < cutoff) {
      this.dropOldest()
    }
  }

  public get count(): number {
    return this.size
  }

  public get sum(): number {
    return this.total
  }

  public mean(): number {
    return this.size === 0 ? 0 : this.total / this.size
  }

  public max(): number {
    let peak = 0
    for (let i = 0; i < this.size; i += 1) {
      const value = this.values[(this.head + i) % this.capacity]
      if (value > peak) peak = value
    }
    return peak
  }

  public clear(): void {
    this.head = 0
    this.size = 0
    this.total = 0
  }

  private dropOldest(): void {
    this.total -= this.values[this.head]
    this.head = (this.head + 1) % this.capacity
    this.size -= 1
    if (this.size === 0) {
      this.total = 0 // shed accumulated floating-point drift
    }
  }
}
