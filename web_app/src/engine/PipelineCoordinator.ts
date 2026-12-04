import { OUTPUT_HEIGHT, OUTPUT_WIDTH } from '../config'
import type { ContentMetrics, FrameMetrics, UpscaleMode } from '../types'
import { AdaptiveController, type FramePlan } from './AdaptiveController'
import { BandwidthEstimator } from './BandwidthEstimator'
import { BenchmarkProfiler } from './BenchmarkProfiler'
import { ContentAnalyzer } from './ContentAnalyzer'
import { FrameBufferPool } from './FrameBufferPool'
import { FrameCapture } from './FrameCapture'
import { GpuFrameProcessor } from './GpuFrameProcessor'
import type { InferenceEngine } from './InferenceEngine'
import { RollingWindow } from './RollingWindow'

/**
 * The rAF loop, kept deliberately thin and entirely outside React.
 *
 * Responsibilities, in order of the per-frame decision tree:
 *
 *   rAF tick ─▶ new video frame? ─▶ AdaptiveController.plan()
 *                                      │
 *            ┌──────────── scale ──────┼────── neural / probe ─────────┐
 *            ▼                         │                               ▼
 *   canvas scaling (or reuse      FrameCapture ─▶ ContentAnalyzer ─▶ static? ─yes▶ reuse cached
 *   cached frame if static)                                            │ no        canvas frame
 *                                                                      ▼
 *                                          FrameBufferPool ─▶ ORT run ─▶ present ─▶ latency feedback
 *
 * The tick itself does O(1) work and never awaits: heavy work happens in an
 * async turn that is guarded by `inFlight`, so at most one frame is ever in
 * the GPU pipeline and a slow frame drops later frames instead of queueing
 * them. React only receives a metrics snapshot a few times per second; there
 * is no per-frame setState.
 *
 * Two frame paths share this decision tree. On the GPU-resident path
 * (`engine.gpuResidentActive`) `GpuFrameProcessor` replaces FrameCapture,
 * FrameBufferPool and Canvas2D: no frame-sized data touches the CPU. The
 * CPU-staged path below is kept for WASM and as an A/B baseline.
 *
 * Nothing here imports React, which keeps the module reusable from a
 * Manifest V3 content script (hand it any <video> and an output <canvas>).
 */

const METRICS_INTERVAL_MS = 250
const HAVE_CURRENT_DATA = 2 // HTMLMediaElement.HAVE_CURRENT_DATA

export interface PipelineDeps {
  video: HTMLVideoElement
  canvas: HTMLCanvasElement
  engine: InferenceEngine
  onMetrics: (metrics: FrameMetrics) => void
  /** Non-fatal pipeline problems (e.g. fallback after a GPU error); null clears. */
  onNotice: (message: string | null) => void
  controller?: AdaptiveController
  analyzer?: ContentAnalyzer
}

type Displayed = 'none' | 'neural' | 'scaled'

export class PipelineCoordinator {
  public readonly controller: AdaptiveController

  private readonly video: HTMLVideoElement
  private readonly engine: InferenceEngine
  private readonly onMetrics: (metrics: FrameMetrics) => void
  private readonly onNotice: (message: string | null) => void
  /** CPU-staged path only (null on the GPU-resident path). */
  private readonly context: CanvasRenderingContext2D | null = null
  private readonly pool: FrameBufferPool | null = null
  private readonly capture: FrameCapture | null = null
  /** GPU-resident path only. */
  private readonly gpu: GpuFrameProcessor | null = null
  private readonly analyzer: ContentAnalyzer
  private readonly bandwidth = new BandwidthEstimator()
  private readonly fpsWindow = new RollingWindow(1000, 512)
  private readonly dutyWindow = new RollingWindow(1000, 256)

  private upscaleMode: UpscaleMode = 'neural'
  private outputVisible = true
  private animationFrame = 0
  private disposed = false
  private inFlight = false
  private noticeActive = false

  private displayed: Displayed = 'none'
  // New-frame detection: rVFC fires once per *decoded* frame, whereas
  // video.currentTime is interpolated and can change on every rAF tick.
  private readonly hasFrameCallback: boolean
  private frameCallbackId = 0
  private frameReady = false
  private lastVideoTime = -1
  private lastTickAt = 0
  private lastPublishAt = 0
  private lastFrameMs = 0

  private inferredFrames = 0
  private bypassedFrames = 0
  private scaledFrames = 0
  private droppedFrames = 0

  public constructor(deps: PipelineDeps) {
    this.video = deps.video
    this.hasFrameCallback = typeof deps.video.requestVideoFrameCallback === 'function'
    this.engine = deps.engine
    this.onMetrics = deps.onMetrics
    this.onNotice = deps.onNotice
    this.controller = deps.controller ?? new AdaptiveController()
    this.analyzer = deps.analyzer ?? new ContentAnalyzer()

    const { gpuDevice, gpuInputBuffer } = deps.engine
    if (deps.engine.gpuResidentActive && gpuDevice && gpuInputBuffer) {
      this.gpu = new GpuFrameProcessor(gpuDevice, deps.canvas, gpuInputBuffer, this.analyzer.grid)
      void gpuDevice.lost.then((info) => {
        if (this.disposed) return
        this.controller.reportFailure(`GPU device lost (${info.reason})`)
        this.onNotice(`The GPU device was lost (${info.message || info.reason}). Reload to recover.`)
      })
      return
    }

    const context = deps.canvas.getContext('2d', { alpha: false })
    if (!context) {
      throw new Error('Canvas2D is required to present upscaled frames.')
    }
    deps.canvas.width = OUTPUT_WIDTH
    deps.canvas.height = OUTPUT_HEIGHT
    // Set once: canvas state persists, so scaling never touches it per frame.
    context.imageSmoothingEnabled = true
    context.imageSmoothingQuality = 'high'
    this.context = context
    this.capture = new FrameCapture()
    this.pool = new FrameBufferPool(1)
    // One persistent tensor per pooled slot, created here and never per frame.
    this.pool.bindTensors((data) => this.engine.createInputTensor(data))
  }

  public start(): void {
    if (this.animationFrame === 0 && !this.disposed) {
      const profiler = BenchmarkProfiler.instance
      profiler.beginSession()
      profiler.setBackend(this.engine.backend)
      this.animationFrame = requestAnimationFrame(this.tick)
      if (this.hasFrameCallback) {
        this.frameCallbackId = this.video.requestVideoFrameCallback(this.onDecodedFrame)
      }
    }
  }

  public setUpscaleMode(mode: UpscaleMode): void {
    if (mode === this.upscaleMode) return
    this.upscaleMode = mode
    // Switching away from neural leaves the canvas showing scaled pixels.
    this.analyzer.invalidate()
    this.invalidateOutput()
    this.displayed = 'none'
    this.requestRepaint() // repaint immediately in the new mode
  }

  /** Hidden output (e.g. "source only" view) pauses all upscaling work. */
  public setOutputVisible(visible: boolean): void {
    this.outputVisible = visible
    this.requestRepaint()
  }

  public dispose(): void {
    this.disposed = true
    cancelAnimationFrame(this.animationFrame)
    if (this.hasFrameCallback) {
      this.video.cancelVideoFrameCallback(this.frameCallbackId)
    }
    // A frame may still be using these buffers; its `finally` finishes the job.
    if (!this.inFlight) this.releaseFrameResources()
  }

  // ---- Frame loop: arrow-function field => no closure allocated per rAF ----
  // Pixel / GPU work stays in rAF. Doing it inside requestVideoFrameCallback
  // stalls Chrome's media clock (currentTime stops advancing).

  private readonly tick = (now: number): void => {
    if (this.disposed) return
    this.animationFrame = requestAnimationFrame(this.tick)

    if (now - this.lastPublishAt >= METRICS_INTERVAL_MS) {
      this.publish(now)
    }

    const video = this.video
    if (
      document.hidden ||
      !this.outputVisible ||
      video.paused ||
      video.ended ||
      video.readyState < HAVE_CURRENT_DATA
    ) {
      this.lastTickAt = 0
      return
    }

    if (this.lastTickAt > 0) {
      this.bandwidth.addPlayback(Math.min(now - this.lastTickAt, 100) / 1000)
    }
    this.lastTickAt = now

    const videoTime = video.currentTime
    if (this.hasFrameCallback && this.frameReady) {
      this.frameReady = false
      this.lastVideoTime = videoTime
    } else if (videoTime === this.lastVideoTime) {
      return
    } else {
      this.lastVideoTime = videoTime
    }

    this.onVideoFrame()
  }

  private readonly onDecodedFrame = (): void => {
    this.frameReady = true
    if (!this.disposed) {
      this.frameCallbackId = this.video.requestVideoFrameCallback(this.onDecodedFrame)
    }
  }

  private requestRepaint(): void {
    this.lastVideoTime = -1
    this.frameReady = true
  }

  private onVideoFrame(): void {
    const started = performance.now()

    if (this.upscaleMode === 'bicubic') {
      this.scaleFrame(started)
      return
    }

    if (this.inFlight) {
      // Pipeline still busy with the previous frame: drop, never queue.
      this.droppedFrames += 1
      return
    }

    const plan = this.controller.plan()
    if (plan === 'scale') {
      // In frame-skip mode a static scene keeps its high-quality cached frame
      // instead of being overwritten with a lower-quality scaled one.
      if (
        this.controller.currentMode === 'frame-skip' &&
        this.analyzer.lastWasStatic &&
        this.hasOutput
      ) {
        this.presentCached()
        this.bypassedFrames += 1
        this.markPresented(started, 'bypassed')
      } else {
        this.scaleFrame(started)
      }
      return
    }

    if (this.gpu) {
      void this.runGpuNeuralTurn(this.gpu, plan, started)
    } else {
      void this.runNeuralTurn(plan, started)
    }
  }

  /**
   * GPU-resident neural turn. `encodeFrame` runs synchronously in this rAF
   * task (the external texture expires with it); everything after the first
   * await only touches GPU buffers we own.
   */
  private async runGpuNeuralTurn(
    gpu: GpuFrameProcessor,
    plan: FramePlan,
    started: number,
  ): Promise<void> {
    this.inFlight = true
    try {
      gpu.encodeFrame(this.video)
      const isStatic = await gpu.readLuma(this.analyzeLuma)
      if (this.disposed) return

      if (isStatic && plan !== 'probe' && gpu.hasOutput) {
        this.presentCached()
        this.bypassedFrames += 1
        this.markPresented(started, 'bypassed')
        return
      }

      this.analyzer.commitReference()
      const inferStart = performance.now()
      // Ownership passes to `gpu`: the output stays alive as the bypass cache.
      gpu.presentOutput(await this.engine.inferGpu())
      this.displayed = 'neural'
      // Real completion (ORT kernels + draw), not just submission: honest
      // latency, and backpressure so the GPU queue never piles up.
      await gpu.settle()
      if (this.disposed) return

      const inferMs = performance.now() - inferStart
      this.engine.lastLatencyMs = inferMs
      BenchmarkProfiler.instance.recordInference(inferMs, this.engine.backend)
      this.inferredFrames += 1

      const total = performance.now() - started
      this.controller.recordLatency(total) // may downshift / recover
      this.dutyWindow.push(started + total, total)
      this.markPresented(started, 'inferred')
    } catch (error) {
      if (this.disposed) return
      this.handleFrameError(error)
    } finally {
      this.inFlight = false
      if (this.disposed) this.releaseFrameResources()
    }
  }

  private readonly analyzeLuma = (luma: Uint32Array): boolean =>
    this.analyzer.analyzeLuma(luma)

  /** Async neural turn. `inFlight` is set synchronously, before the first await. */
  private async runNeuralTurn(plan: FramePlan, started: number): Promise<void> {
    const pool = this.pool
    const capture = this.capture
    if (!pool || !capture) return
    const slot = pool.acquire()
    if (!slot || !slot.tensor) {
      if (slot) pool.release(slot)
      this.droppedFrames += 1
      this.controller.cancelPlanned(plan)
      return
    }

    this.inFlight = true
    try {
      await capture.capture(this.video, slot.rgba)
      if (this.disposed) return

      const isStatic = this.analyzer.analyze(slot.rgba)
      if (isStatic && plan !== 'probe' && pool.hasOutput) {
        // Bypass: skip fill + inference + readback entirely. The canvas
        // already shows (or is cheaply restored to) the cached upscale, so
        // GPU work for this frame is zero.
        this.presentCached()
        this.bypassedFrames += 1
        this.markPresented(started, 'bypassed')
        return
      }

      this.analyzer.commitReference() // this frame becomes the new cache key
      pool.fillInput(slot)

      const output = await this.engine.infer(slot.tensor)
      try {
        const data = await output.getData()
        if (!(data instanceof Float32Array)) {
          throw new Error('The SR model returned an output type other than float32.')
        }
        pool.writeOutput(data)
      } finally {
        output.dispose() // release the runtime-owned readback immediately
      }
      if (this.disposed) return

      this.presentNeural()
      this.inferredFrames += 1

      const total = performance.now() - started
      this.controller.recordLatency(total) // may downshift / recover
      this.dutyWindow.push(started + total, total)
      this.markPresented(started, 'inferred')
    } catch (error) {
      this.handleFrameError(error)
    } finally {
      pool.release(slot)
      this.inFlight = false
      if (this.disposed) this.releaseFrameResources()
    }
  }

  private handleFrameError(error: unknown): void {
    const message = error instanceof Error ? error.message : 'Frame inference failed.'
    this.analyzer.invalidate()
    this.invalidateOutput()
    this.displayed = 'none'
    this.controller.reportFailure(message)
    this.noticeActive = true
    this.onNotice(`GPU inference failed (${message}). Using canvas scaling; will retry.`)
  }

  // ---- Path-agnostic helpers ----

  private get hasOutput(): boolean {
    return this.gpu ? this.gpu.hasOutput : (this.pool?.hasOutput ?? false)
  }

  private invalidateOutput(): void {
    this.gpu?.invalidateOutput()
    this.pool?.invalidateOutput()
  }

  private releaseFrameResources(): void {
    this.gpu?.dispose()
    this.pool?.dispose()
  }

  // ---- Presentation ----

  /** CPU-staged path: upload the pooled ImageData. */
  private presentNeural(): void {
    if (this.context && this.pool) {
      this.context.putImageData(this.pool.outputImage, 0, 0)
    }
    this.displayed = 'neural'
  }

  /** Reuses the cached upscale; a no-op unless scaled pixels overwrote it. */
  private presentCached(): void {
    if (this.displayed === 'neural') return
    if (this.gpu) {
      this.gpu.presentCached()
      this.displayed = 'neural'
    } else {
      this.presentNeural()
    }
  }

  private scaleFrame(started: number): void {
    if (this.gpu) {
      this.gpu.presentScaled(this.video)
    } else if (this.context) {
      this.context.drawImage(this.video, 0, 0, OUTPUT_WIDTH, OUTPUT_HEIGHT)
    }
    this.displayed = 'scaled'
    this.scaledFrames += 1
    this.markPresented(started, 'scaled')
  }

  private markPresented(started: number, kind: 'inferred' | 'bypassed' | 'scaled'): void {
    const now = performance.now()
    this.lastFrameMs = now - started
    this.fpsWindow.push(now, 1)
    BenchmarkProfiler.instance.recordPresentedFrame(this.lastFrameMs, kind)
  }

  // ---- Metrics (runs a few times per second; allocation is fine here) ----

  private publish(now: number): void {
    this.lastPublishAt = now
    const perfNow = performance.now()
    this.fpsWindow.evict(perfNow)
    this.dutyWindow.evict(perfNow)

    if (this.noticeActive && this.controller.currentMode !== 'canvas-fallback') {
      this.noticeActive = false
      this.onNotice(null)
    }

    const analysed = this.inferredFrames + this.bypassedFrames
    const content: ContentMetrics = {
      inferredFrames: this.inferredFrames,
      bypassedFrames: this.bypassedFrames,
      scaledFrames: this.scaledFrames,
      droppedFrames: this.droppedFrames,
      bypassRatio: analysed === 0 ? 0 : this.bypassedFrames / analysed,
      neuralDutyPercent: Math.min(100, this.dutyWindow.sum / 10), // ms per 1000 ms → %
      meanDiff: this.analyzer.stats.meanDiff,
    }

    this.onMetrics({
      backend: this.engine.backend,
      inferenceLatencyMs: this.engine.lastLatencyMs,
      frameTimeMs: this.lastFrameMs,
      fps: this.fpsWindow.count,
      pooledMemoryMb: (this.gpu?.byteLength ?? this.pool?.byteLength ?? 0) / (1024 * 1024),
      zeroCopyCapture: this.gpu !== null || (this.capture?.usingZeroCopyPath ?? false),
      gpuResident: this.gpu !== null,
      adaptive: this.controller.getSnapshot(),
      content,
      bandwidth: this.bandwidth.snapshot(),
    })
  }
}
