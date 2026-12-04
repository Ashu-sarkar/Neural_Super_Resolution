import type { BackendKind } from '../types'

/**
 * Chrome-only heap counters. Reading `usedJSHeapSize` is a field load; it does
 * not force a GC. Never retain the returned numbers in boxed objects on the
 * hot path — write them into the preallocated rings below.
 */
interface ChromeMemoryInfo {
  usedJSHeapSize: number
  totalJSHeapSize: number
  jsHeapSizeLimit: number
}

interface ChromePerformance extends Performance {
  readonly memory?: ChromeMemoryInfo
}

export type ActiveBackendLabel = 'WebGPU' | 'WASM'

export interface MetricSummary {
  avg: number
  p95: number
  p99: number
  min: number
  max: number
  samples: number
}

export interface TelemetrySample {
  /** Milliseconds since session start (`performance.now()` origin). */
  t: number
  inferenceLatency: number
  frameRenderTime: number
  heapUsageMB: number
  bypassed: boolean
  sustainedFPS: number
}

export interface BenchmarkTestReport {
  generatedAt: string
  sessionStartedAt: string
  sessionDurationMs: number
  hardware: {
    userAgent: string
    hardwareConcurrency: number
    deviceMemoryGB: number | null
  }
  activeBackend: ActiveBackendLabel
  heapProfilingSupported: boolean
  targets: {
    inferenceLatencyMs: number
    sustainedFPS: number
    frameBudgetMs: number
  }
  summary: {
    inferenceLatency: MetricSummary
    frameRenderTime: MetricSummary
    sustainedFPS: number
    /** presentedFrames / session seconds — immune to a throttled 1 s window. */
    averageFPS: number
    heapUsageMB: MetricSummary
    gcSpikes: number
    bypassRate: number
    presentedFrames: number
    inferredFrames: number
    bypassedFrames: number
    heapStable: boolean
  }
  samples: TelemetrySample[]
}

const SAMPLE_CAP = 16384
const HIST_BINS = 2000
const HIST_BIN_MS = 0.1
const FPS_WINDOW_MS = 1000
const GC_SPIKE_MS = 25
const HEAP_SHIFT_MB = 2
const FRAME_BUDGET_MS = 1000 / 60
const TARGET_INFERENCE_MS = 12
const TARGET_FPS = 60
const SLOW_INFERENCE_WARN_MS = FRAME_BUDGET_MS
const WARN_COOLDOWN_MS = 1000
const BYTES_PER_MB = 1024 * 1024

function backendLabel(kind: BackendKind): ActiveBackendLabel {
  return kind === 'webgpu' ? 'WebGPU' : 'WASM'
}

/**
 * In-browser telemetry collector. All per-frame writes are scalar stores into
 * typed rings — no object literals, no `Date`, no `console` on the happy path.
 */
export class BenchmarkProfiler {
  private static singleton: BenchmarkProfiler | null = null

  public static get instance(): BenchmarkProfiler {
    if (!BenchmarkProfiler.singleton) {
      BenchmarkProfiler.singleton = new BenchmarkProfiler()
      ;(globalThis as typeof globalThis & { __nsrProfiler?: BenchmarkProfiler }).__nsrProfiler =
        BenchmarkProfiler.singleton
    }
    return BenchmarkProfiler.singleton
  }

  private readonly heap: ChromeMemoryInfo | undefined
  private readonly inferMs = new Float64Array(SAMPLE_CAP)
  private readonly frameMs = new Float64Array(SAMPLE_CAP)
  private readonly heapMB = new Float64Array(SAMPLE_CAP)
  private readonly sampleT = new Float64Array(SAMPLE_CAP)
  private readonly bypassed = new Uint8Array(SAMPLE_CAP)
  private readonly fpsAtSample = new Float32Array(SAMPLE_CAP)
  private readonly inferHist = new Uint32Array(HIST_BINS)
  private readonly frameHist = new Uint32Array(HIST_BINS)
  private readonly fpsTimes = new Float64Array(512)

  private active = false
  private originMs = 0
  private wallOriginMs = 0
  private write = 0
  private stored = 0
  private wrapped = false

  private presented = 0
  private inferred = 0
  private bypassCount = 0
  private gcSpikes = 0

  private inferSum = 0
  private inferMin = Infinity
  private inferMax = 0
  private frameSum = 0
  private frameMin = Infinity
  private frameMax = 0
  private heapSum = 0
  private heapMin = Infinity
  private heapMax = 0
  private lastHeapMB = 0
  private hasHeapSample = false

  private fpsHead = 0
  private fpsSize = 0
  private lastFps = 0
  private lastWarnAt = -Infinity
  private lastInferenceMs = 0
  private backend: ActiveBackendLabel = 'WASM'

  private constructor() {
    this.heap = (performance as ChromePerformance).memory
  }

  public get heapSupported(): boolean {
    return this.heap !== undefined
  }

  /** Call when the live pipeline starts. Allocates nothing after construction. */
  public beginSession(): void {
    this.active = true
    this.originMs = performance.now()
    this.wallOriginMs = Date.now()
    this.write = 0
    this.stored = 0
    this.wrapped = false
    this.presented = 0
    this.inferred = 0
    this.bypassCount = 0
    this.gcSpikes = 0
    this.inferSum = 0
    this.inferMin = Infinity
    this.inferMax = 0
    this.frameSum = 0
    this.frameMin = Infinity
    this.frameMax = 0
    this.heapSum = 0
    this.heapMin = Infinity
    this.heapMax = 0
    this.lastHeapMB = 0
    this.hasHeapSample = false
    this.fpsHead = 0
    this.fpsSize = 0
    this.lastFps = 0
    this.lastWarnAt = -Infinity
    this.lastInferenceMs = 0
    this.inferHist.fill(0)
    this.frameHist.fill(0)
  }

  public setBackend(kind: BackendKind): void {
    this.backend = backendLabel(kind)
  }

  /**
   * `session.run()` wall time. Scalar-only; skipped until `beginSession`.
   * Warns (throttled) when WebGPU inference misses a 60 FPS slice.
   */
  public recordInference(latencyMs: number, kind: BackendKind): void {
    if (!this.active) return
    this.backend = backendLabel(kind)
    this.lastInferenceMs = latencyMs
    this.inferred += 1
    this.inferSum += latencyMs
    if (latencyMs < this.inferMin) this.inferMin = latencyMs
    if (latencyMs > this.inferMax) this.inferMax = latencyMs
    this.inferHist[this.bin(latencyMs)] += 1

    if (kind === 'webgpu' && latencyMs > SLOW_INFERENCE_WARN_MS) {
      const now = performance.now()
      if (now - this.lastWarnAt >= WARN_COOLDOWN_MS) {
        this.lastWarnAt = now
        console.warn(
          `[BenchmarkProfiler] WebGPU inferenceLatency ${latencyMs.toFixed(2)} ms exceeds ${SLOW_INFERENCE_WARN_MS.toFixed(1)} ms frame budget.`,
        )
      }
    }
  }

  /** End-to-end capture → present. Called from the rAF coordinator, not React. */
  public recordPresentedFrame(
    frameMs: number,
    kind: 'inferred' | 'bypassed' | 'scaled',
  ): void {
    if (!this.active) return

    const now = performance.now()
    const heapMB = this.readHeapMB()

    this.presented += 1
    this.frameSum += frameMs
    if (frameMs < this.frameMin) this.frameMin = frameMs
    if (frameMs > this.frameMax) this.frameMax = frameMs
    this.frameHist[this.bin(frameMs)] += 1

    const wasBypassed = kind === 'bypassed'
    if (wasBypassed) this.bypassCount += 1

    this.heapSum += heapMB
    if (heapMB < this.heapMin) this.heapMin = heapMB
    if (heapMB > this.heapMax) this.heapMax = heapMB

    if (frameMs > GC_SPIKE_MS && this.heap && this.hasHeapSample) {
      const drop = this.lastHeapMB - heapMB
      const surge = heapMB - this.lastHeapMB
      if (drop >= HEAP_SHIFT_MB || surge >= HEAP_SHIFT_MB) {
        this.gcSpikes += 1
      }
    }
    this.lastHeapMB = heapMB
    this.hasHeapSample = true

    this.pushFps(now)
    const fps = this.lastFps

    const i = this.write
    this.sampleT[i] = now - this.originMs
    this.inferMs[i] = kind === 'inferred' ? this.lastInferenceMs : 0
    this.frameMs[i] = frameMs
    this.heapMB[i] = heapMB
    this.bypassed[i] = wasBypassed ? 1 : 0
    this.fpsAtSample[i] = fps
    this.write = (i + 1) % SAMPLE_CAP
    if (this.stored < SAMPLE_CAP) this.stored += 1
    else this.wrapped = true
  }

  public exportTestReport(): BenchmarkTestReport {
    const now = performance.now()
    const inferCount = this.inferred
    const frameCount = this.presented
    const heapCount = this.hasHeapSample ? frameCount : 0

    return {
      generatedAt: new Date().toISOString(),
      sessionStartedAt: new Date(this.wallOriginMs).toISOString(),
      sessionDurationMs: this.active ? now - this.originMs : 0,
      hardware: {
        userAgent: typeof navigator === 'undefined' ? 'unknown' : navigator.userAgent,
        hardwareConcurrency:
          typeof navigator === 'undefined' ? 0 : navigator.hardwareConcurrency || 0,
        deviceMemoryGB: deviceMemoryGB(),
      },
      activeBackend: this.backend,
      heapProfilingSupported: this.heapSupported,
      targets: {
        inferenceLatencyMs: TARGET_INFERENCE_MS,
        sustainedFPS: TARGET_FPS,
        frameBudgetMs: FRAME_BUDGET_MS,
      },
      summary: {
        inferenceLatency: this.summarize(
          inferCount,
          this.inferSum,
          this.inferMin,
          this.inferMax,
          this.inferHist,
        ),
        frameRenderTime: this.summarize(
          frameCount,
          this.frameSum,
          this.frameMin,
          this.frameMax,
          this.frameHist,
        ),
        sustainedFPS: this.lastFps,
        averageFPS:
          frameCount === 0 || now <= this.originMs
            ? 0
            : frameCount / ((now - this.originMs) / 1000),
        heapUsageMB: this.summarize(heapCount, this.heapSum, this.heapMin, this.heapMax),
        gcSpikes: this.gcSpikes,
        bypassRate: frameCount === 0 ? 0 : this.bypassCount / frameCount,
        presentedFrames: frameCount,
        inferredFrames: inferCount,
        bypassedFrames: this.bypassCount,
        heapStable: this.heapSupported && this.gcSpikes === 0 && frameCount > 0,
      },
      samples: this.collectSamples(),
    }
  }

  private readHeapMB(): number {
    return this.heap ? this.heap.usedJSHeapSize / BYTES_PER_MB : 0
  }

  private bin(ms: number): number {
    if (ms <= 0) return 0
    const index = Math.floor(ms / HIST_BIN_MS)
    return index >= HIST_BINS ? HIST_BINS - 1 : index
  }

  private pushFps(now: number): void {
    const cap = this.fpsTimes.length
    if (this.fpsSize === cap) {
      this.fpsHead = (this.fpsHead + 1) % cap
      this.fpsSize -= 1
    }
    this.fpsTimes[(this.fpsHead + this.fpsSize) % cap] = now
    this.fpsSize += 1
    const cutoff = now - FPS_WINDOW_MS
    while (this.fpsSize > 0 && this.fpsTimes[this.fpsHead] < cutoff) {
      this.fpsHead = (this.fpsHead + 1) % cap
      this.fpsSize -= 1
    }
    this.lastFps = this.fpsSize
  }

  private summarize(
    count: number,
    sum: number,
    min: number,
    max: number,
    hist?: Uint32Array,
  ): MetricSummary {
    if (count === 0) {
      return { avg: 0, p95: 0, p99: 0, min: 0, max: 0, samples: 0 }
    }
    return {
      avg: sum / count,
      p95: hist ? percentile(hist, count, 0.95) : 0,
      p99: hist ? percentile(hist, count, 0.99) : 0,
      min: Number.isFinite(min) ? min : 0,
      max,
      samples: count,
    }
  }

  private collectSamples(): TelemetrySample[] {
    const count = this.stored
    const samples = new Array<TelemetrySample>(count)
    const start = this.wrapped ? this.write : 0
    for (let n = 0; n < count; n += 1) {
      const i = (start + n) % SAMPLE_CAP
      samples[n] = {
        t: this.sampleT[i],
        inferenceLatency: this.inferMs[i],
        frameRenderTime: this.frameMs[i],
        heapUsageMB: this.heapMB[i],
        bypassed: this.bypassed[i] === 1,
        sustainedFPS: this.fpsAtSample[i],
      }
    }
    return samples
  }
}

function percentile(hist: Uint32Array, total: number, p: number): number {
  const target = Math.max(1, Math.ceil(total * p))
  let acc = 0
  for (let i = 0; i < hist.length; i += 1) {
    acc += hist[i]
    if (acc >= target) return i * HIST_BIN_MS
  }
  return (hist.length - 1) * HIST_BIN_MS
}

function deviceMemoryGB(): number | null {
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory
  return typeof memory === 'number' ? memory : null
}

export const TARGET_INFERENCE_LATENCY_MS = TARGET_INFERENCE_MS
export const TARGET_SUSTAINED_FPS = TARGET_FPS
