import { RollingWindow } from './RollingWindow'

/**
 * Performance governor for the neural pipeline.
 *
 *   full-neural ──(rolling > 30 ms)──▶ frame-skip ──(rolling > 30 ms)──▶ canvas-fallback
 *        ▲                                 │                                    │
 *        └────(rolling < 26 ms)────────────┘◀──(probe frames < 26 ms)──────────┘
 *
 * Latency is the end-to-end cost of a *neural* frame (capture → inference →
 * readback → present), averaged over a sliding 1 s window. Bypassed and
 * canvas-scaled frames are deliberately excluded: they are nearly free, and
 * counting them would mask a struggling GPU and cause mode flapping.
 *
 * Because the fallback mode produces no neural samples, recovery relies on
 * short "probe" bursts with exponential backoff instead of the window.
 */

export type PerformanceMode = 'full-neural' | 'frame-skip' | 'canvas-fallback'

/**
 * What the coordinator should do with the next video frame.
 *  - `neural`: run the pipeline (content analysis may still bypass inference)
 *  - `probe`:  run inference unconditionally to test GPU recovery
 *  - `scale`:  cheap canvas scaling, no GPU inference
 */
export type FramePlan = 'neural' | 'probe' | 'scale'

export interface AdaptiveOptions {
  /** Rolling latency above this triggers a downshift. */
  degradeAboveMs: number
  /** Rolling latency below this allows recovery (hysteresis gap vs. degrade). */
  recoverBelowMs: number
  windowMs: number
  /** Minimum samples in the window before any decision is made. */
  minSamples: number
  /** Minimum time in a mode before it may change again. */
  minDwellMs: number
  probeFrames: number
  probeBackoffMs: number
  probeBackoffMaxMs: number
  /** Minimum interval between snapshot refreshes / listener notifications. */
  publishIntervalMs: number
}

export const DEFAULT_ADAPTIVE_OPTIONS: AdaptiveOptions = {
  // Matches the 30 ms end-to-end budget (FastSR measures ~27-28 ms); a
  // tighter threshold would alternate bicubic frames in and cost quality.
  degradeAboveMs: 30,
  recoverBelowMs: 26,
  windowMs: 1000,
  minSamples: 6,
  minDwellMs: 1500,
  probeFrames: 3,
  probeBackoffMs: 3000,
  probeBackoffMaxMs: 15000,
  publishIntervalMs: 250,
}

/** Immutable view of controller state, safe to hand straight to React. */
export interface AdaptiveSnapshot {
  readonly mode: PerformanceMode
  readonly label: string
  readonly description: string
  readonly rollingLatencyMs: number
  readonly peakLatencyMs: number
  readonly samples: number
  readonly probing: boolean
  /** Milliseconds until the next GPU recovery probe (fallback mode only). */
  readonly nextProbeInMs: number | null
  readonly transitions: number
  readonly lastReason: string
}

const MODE_COPY: Record<PerformanceMode, { label: string; description: string }> = {
  'full-neural': {
    label: 'Full neural',
    description: 'FastSR ×2 on every frame',
  },
  'frame-skip': {
    label: 'Frame skipping',
    description: 'Neural on alternate frames, canvas scaling between',
  },
  'canvas-fallback': {
    label: 'Canvas fallback',
    description: 'Canvas scaling while the GPU recovers',
  },
}

export const INITIAL_ADAPTIVE_SNAPSHOT: AdaptiveSnapshot = {
  mode: 'full-neural',
  ...MODE_COPY['full-neural'],
  rollingLatencyMs: 0,
  peakLatencyMs: 0,
  samples: 0,
  probing: false,
  nextProbeInMs: null,
  transitions: 0,
  lastReason: 'Waiting for samples',
}

type Listener = () => void

export class AdaptiveController {
  private readonly options: AdaptiveOptions
  private readonly clock: () => number
  private readonly window: RollingWindow
  private readonly listeners = new Set<Listener>()

  private mode: PerformanceMode = 'full-neural'
  private modeSince: number
  private transitions = 0
  private lastReason = INITIAL_ADAPTIVE_SNAPSHOT.lastReason

  // frame-skip state
  private neuralTurn = false

  // canvas-fallback / probe state
  private backoffMs: number
  private nextProbeAt = 0
  private probeRemaining = 0 // probe frames still to be *issued*
  private probeOutstanding = 0 // probe frames issued but not yet measured
  private probeSum = 0
  private probeCount = 0

  private snapshot: AdaptiveSnapshot = INITIAL_ADAPTIVE_SNAPSHOT
  private lastPublish = Number.NEGATIVE_INFINITY

  public constructor(
    options: Partial<AdaptiveOptions> = {},
    clock: () => number = () => performance.now(),
  ) {
    this.options = { ...DEFAULT_ADAPTIVE_OPTIONS, ...options }
    this.clock = clock
    this.window = new RollingWindow(this.options.windowMs)
    this.backoffMs = this.options.probeBackoffMs
    this.modeSince = clock()
  }

  // ---- React-facing state interface (useSyncExternalStore compatible) ----

  public subscribe = (listener: Listener): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  /** Referentially stable between refreshes, as useSyncExternalStore requires. */
  public getSnapshot = (): AdaptiveSnapshot => this.snapshot

  // ---- Coordinator-facing hot path (allocation-free) ----

  /** Live mode (the snapshot is throttled; decisions must use this). */
  public get currentMode(): PerformanceMode {
    return this.mode
  }

  /** Called once per video frame the coordinator is willing to process. */
  public plan(): FramePlan {
    const now = this.clock()
    let plan: FramePlan

    switch (this.mode) {
      case 'full-neural':
        plan = 'neural'
        break
      case 'frame-skip':
        // Skipped turns are drawn with canvas scaling instead of repeating
        // the previous frame, so output cadence stays at the video frame rate.
        this.neuralTurn = !this.neuralTurn
        plan = this.neuralTurn ? 'neural' : 'scale'
        break
      case 'canvas-fallback':
        if (this.probeRemaining === 0 && this.probeOutstanding === 0 && now >= this.nextProbeAt) {
          this.probeRemaining = this.options.probeFrames
          this.probeSum = 0
          this.probeCount = 0
        }
        if (this.probeRemaining > 0) {
          this.probeRemaining -= 1
          this.probeOutstanding += 1
          plan = 'probe'
        } else {
          plan = 'scale'
        }
        break
    }

    this.maybePublish(now)
    return plan
  }

  /** Feed the end-to-end latency of a completed neural (or probe) frame. */
  public recordLatency(ms: number): void {
    const now = this.clock()

    if (this.mode === 'canvas-fallback') {
      this.recordProbe(ms, now)
      return
    }

    this.window.push(now, ms)
    this.window.evict(now)

    if (
      now - this.modeSince >= this.options.minDwellMs &&
      this.window.count >= this.options.minSamples
    ) {
      const rolling = this.window.mean()
      if (rolling > this.options.degradeAboveMs) {
        this.degrade(rolling)
      } else if (rolling < this.options.recoverBelowMs && this.mode === 'frame-skip') {
        this.enter(
          'full-neural',
          `Rolling latency ${rolling.toFixed(1)} ms < ${this.options.recoverBelowMs} ms`,
          now,
        )
      }
    }

    this.maybePublish(now)
  }

  /** A planned neural/probe frame was abandoned (dropped, errored, bypassed). */
  public cancelPlanned(plan: FramePlan): void {
    if (plan === 'probe' && this.probeOutstanding > 0) {
      this.probeOutstanding -= 1
      this.probeRemaining += 1 // re-issue it on a later frame
    }
  }

  /** Hard failure (device lost, OOM, runtime error): drop to canvas scaling. */
  public reportFailure(reason: string): void {
    const now = this.clock()
    if (this.mode === 'canvas-fallback') {
      this.scheduleNextProbe(now, true)
      this.probeRemaining = 0
      this.probeOutstanding = 0
    } else {
      this.enter('canvas-fallback', `Inference error: ${reason}`, now)
    }
    this.maybePublish(now, true)
  }

  /** Clears measurements, e.g. when playback is seeked or the source changes. */
  public reset(): void {
    this.window.clear()
    this.modeSince = this.clock()
  }

  // ---- Internals ----

  private degrade(rolling: number): void {
    const now = this.clock()
    const reason = `Rolling latency ${rolling.toFixed(1)} ms > ${this.options.degradeAboveMs} ms`
    this.enter(this.mode === 'full-neural' ? 'frame-skip' : 'canvas-fallback', reason, now)
  }

  private recordProbe(ms: number, now: number): void {
    if (this.probeOutstanding === 0) return // stale result from before the mode change
    this.probeOutstanding -= 1
    this.probeSum += ms
    this.probeCount += 1

    if (this.probeCount < this.options.probeFrames) return

    const mean = this.probeSum / this.probeCount
    this.probeCount = 0
    this.probeSum = 0

    if (mean < this.options.recoverBelowMs) {
      this.backoffMs = this.options.probeBackoffMs
      // Step up one tier at a time; frame-skip proves itself before full neural.
      this.enter('frame-skip', `GPU recovered: probe mean ${mean.toFixed(1)} ms`, now)
    } else {
      this.scheduleNextProbe(now, true)
    }
    this.maybePublish(now, true)
  }

  private scheduleNextProbe(now: number, backoff: boolean): void {
    if (backoff) {
      this.backoffMs = Math.min(this.backoffMs * 2, this.options.probeBackoffMaxMs)
    }
    this.nextProbeAt = now + this.backoffMs
  }

  private enter(mode: PerformanceMode, reason: string, now: number): void {
    this.mode = mode
    this.modeSince = now
    this.transitions += 1
    this.lastReason = reason
    this.neuralTurn = false
    this.window.clear() // measure the new mode from scratch
    this.probeRemaining = 0
    this.probeOutstanding = 0
    this.probeSum = 0
    this.probeCount = 0
    if (mode === 'canvas-fallback') {
      this.scheduleNextProbe(now, false)
    }
    this.maybePublish(now, true)
  }

  private maybePublish(now: number, force = false): void {
    if (!force && now - this.lastPublish < this.options.publishIntervalMs) return
    this.lastPublish = now
    this.window.evict(now)

    const copy = MODE_COPY[this.mode]
    this.snapshot = {
      mode: this.mode,
      label: copy.label,
      description: copy.description,
      rollingLatencyMs: this.window.mean(),
      peakLatencyMs: this.window.max(),
      samples: this.window.count,
      probing: this.probeRemaining > 0 || this.probeOutstanding > 0,
      nextProbeInMs:
        this.mode === 'canvas-fallback' ? Math.max(0, this.nextProbeAt - now) : null,
      transitions: this.transitions,
      lastReason: this.lastReason,
    }
    for (const listener of this.listeners) listener()
  }
}
