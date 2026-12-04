import type * as OrtTypes from 'onnxruntime-web'

import { resolveAssetUrl } from '../assets'
import {
  INPUT_FLOAT_COUNT,
  INPUT_HALF_BYTES,
  INPUT_SHAPE,
  MODEL_PATH,
  MODEL_PATH_FP16_IO,
  ORT_WASM_DIR,
} from '../config'
import type { BackendKind } from '../types'
import { BenchmarkProfiler } from './BenchmarkProfiler'

type OrtModule = typeof OrtTypes

export interface InferenceEngineOptions {
  /**
   * Keep frames on the GPU end to end (FP16 in/out, IO binding). When false,
   * or when WebGPU is unavailable, the CPU-staged FP32 path is used.
   */
  gpuResident: boolean
  /** Override the GPU-resident model (benchmarks / A-B tests). */
  gpuModelPath?: string
}

/**
 * Two execution paths share this class:
 *
 *  - GPU-resident (`gpuResidentActive`): the FP16-IO model runs on WebGPU
 *    with its input bound to a persistent GPUBuffer that a compute shader
 *    fills, and its output left on the GPU (`preferredOutputLocation`). No
 *    pixel data ever crosses to the CPU.
 *  - CPU-staged: the original FP32-IO model fed from a Float32Array and read
 *    back to the CPU. Used for WASM and as an A/B baseline (`?pipeline=cpu`).
 */
export class InferenceEngine {
  private ort: OrtModule | null = null
  private session: OrtTypes.InferenceSession | null = null
  private running = false
  private readonly wantGpuResident: boolean
  private readonly gpuModelPath: string

  public backend: BackendKind = 'wasm'
  /** Most recent inference time. GPU path: run + GPU completion; CPU path: `session.run`. */
  public lastLatencyMs = 0

  /** Shared with ONNX Runtime; set only on the GPU-resident path. */
  public gpuDevice: GPUDevice | null = null
  /** FP16 NCHW model input, written by `GpuFrameProcessor`'s compute shader. */
  public gpuInputBuffer: GPUBuffer | null = null
  private gpuInputTensor: OrtTypes.Tensor | null = null

  public constructor(options: InferenceEngineOptions = { gpuResident: true }) {
    this.wantGpuResident = options.gpuResident
    this.gpuModelPath = options.gpuModelPath ?? MODEL_PATH_FP16_IO
  }

  public get gpuResidentActive(): boolean {
    return this.gpuInputTensor !== null
  }

  public async init(): Promise<void> {
    this.ort = await this.loadRuntime()
    this.ort.env.wasm.wasmPaths = resolveAssetUrl(ORT_WASM_DIR)
    this.ort.env.wasm.numThreads = 1
    this.ort.env.wasm.proxy = false // proxy mode would transfer (detach) pooled buffers

    if ('gpu' in navigator) {
      try {
        if (this.wantGpuResident) {
          await this.createGpuResidentSession()
        } else {
          await this.createSession(MODEL_PATH, ['webgpu', 'wasm'])
        }
        this.backend = 'webgpu'
        return
      } catch (error) {
        console.warn('WebGPU session creation failed; retrying with WASM.', error)
        this.releaseGpuResources()
      }
    }

    await this.createSession(MODEL_PATH, ['wasm'])
    this.backend = 'wasm'
  }

  public async warmup(): Promise<void> {
    this.assertReady()

    try {
      await this.runWarmupPass()
    } catch (error) {
      if (this.backend !== 'webgpu') {
        throw error
      }

      console.warn('WebGPU warmup failed; rebuilding the session with WASM.', error)
      this.releaseGpuResources()
      await this.createSession(MODEL_PATH, ['wasm'])
      this.backend = 'wasm'
      await this.runWarmupPass()
    }
  }

  /**
   * Wraps pooled memory in a tensor WITHOUT copying. Call once per pool slot
   * (see `FrameBufferPool.bindTensors`), never per frame.
   */
  public createInputTensor(buffer: Float32Array): OrtTypes.Tensor {
    if (!this.ort) {
      throw new Error('ONNX Runtime has not been loaded.')
    }
    return new this.ort.Tensor('float32', buffer, [...INPUT_SHAPE])
  }

  /**
   * CPU-staged inference. The caller keeps ownership of `inputTensor` (it is
   * pooled and reused); the returned output tensor is runtime-owned and must
   * be `dispose()`d by the caller once its data has been consumed.
   */
  public async infer(inputTensor: OrtTypes.Tensor): Promise<OrtTypes.Tensor> {
    const start = performance.now()
    const output = await this.run(inputTensor)
    this.lastLatencyMs = performance.now() - start
    BenchmarkProfiler.instance.recordInference(this.lastLatencyMs, this.backend)
    return output
  }

  /**
   * GPU-resident inference on `gpuInputBuffer`. Resolves once the work is
   * submitted, NOT when the GPU finishes; the output tensor's `gpuBuffer` is
   * valid for further queue work and must be `dispose()`d by the caller after
   * that work completes. Timing is recorded by the caller, which can wait for
   * real GPU completion.
   */
  public async inferGpu(): Promise<OrtTypes.Tensor> {
    if (!this.gpuInputTensor) {
      throw new Error('The GPU-resident path is not active.')
    }
    return this.run(this.gpuInputTensor)
  }

  public dispose(): void {
    void this.session?.release()
    this.session = null
    this.releaseGpuResources()
  }

  /** The session is not re-entrant: overlapping runs corrupt its IO state. */
  private async run(inputTensor: OrtTypes.Tensor): Promise<OrtTypes.Tensor> {
    const session = this.assertReady()
    if (this.running) {
      throw new Error('Inference already in flight; frames must not overlap.')
    }

    this.running = true
    try {
      const outputs = await session.run({
        [session.inputNames[0]]: inputTensor,
      })
      const output = outputs[session.outputNames[0]]
      if (!output || !('dims' in output)) {
        throw new Error('The model did not return a tensor output.')
      }
      return output as OrtTypes.Tensor
    } finally {
      this.running = false
    }
  }

  private async loadRuntime(): Promise<OrtModule> {
    try {
      return await import('onnxruntime-web/webgpu')
    } catch (error) {
      console.warn('The WebGPU runtime bundle could not load; using WASM.', error)
      return import('onnxruntime-web')
    }
  }

  private async createGpuResidentSession(): Promise<void> {
    const ort = this.requireOrt()
    // WebGPU only: a silent WASM partition would bounce tensors to the CPU.
    await this.createSession(this.gpuModelPath, ['webgpu'], {
      preferredOutputLocation: 'gpu-buffer',
    })

    // After the first WebGPU session exists this resolves to ORT's own
    // device, so our shaders and ORT share one queue (ordering guaranteed).
    const device = await ort.env.webgpu.device
    const buffer = device.createBuffer({
      label: 'fsrcnn-input-fp16',
      size: INPUT_HALF_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    })
    this.gpuDevice = device
    this.gpuInputBuffer = buffer
    this.gpuInputTensor = ort.Tensor.fromGpuBuffer(buffer, {
      dataType: 'float16',
      dims: [...INPUT_SHAPE],
    })
  }

  private async createSession(
    modelPath: string,
    executionProviders: Array<'webgpu' | 'wasm'>,
    extra: Partial<OrtTypes.InferenceSession.SessionOptions> = {},
  ): Promise<void> {
    const ort = this.requireOrt()
    await this.session?.release()
    this.session = null
    this.session = await ort.InferenceSession.create(resolveAssetUrl(modelPath), {
      executionProviders,
      graphOptimizationLevel: 'all',
      ...extra,
    })
  }

  private releaseGpuResources(): void {
    // A tensor created by fromGpuBuffer does not own its buffer.
    this.gpuInputTensor?.dispose()
    this.gpuInputTensor = null
    this.gpuInputBuffer?.destroy()
    this.gpuInputBuffer = null
    this.gpuDevice = null
  }

  /** Init-time only: allocating here is fine, it never runs in the frame loop. */
  private async runWarmupPass(): Promise<void> {
    const ort = this.requireOrt()
    // Several passes so shader compile is not billed to the first live frames.
    if (this.gpuInputTensor && this.gpuDevice) {
      for (let pass = 0; pass < 5; pass += 1) {
        const output = await this.inferGpu()
        await this.gpuDevice.queue.onSubmittedWorkDone()
        output.dispose()
      }
      return
    }

    const input = new ort.Tensor('float32', new Float32Array(INPUT_FLOAT_COUNT), [
      ...INPUT_SHAPE,
    ])
    try {
      for (let pass = 0; pass < 5; pass += 1) {
        const output = await this.infer(input)
        output.dispose()
      }
    } finally {
      input.dispose()
    }
  }

  private requireOrt(): OrtModule {
    if (!this.ort) {
      throw new Error('ONNX Runtime has not been loaded.')
    }
    return this.ort
  }

  private assertReady(): OrtTypes.InferenceSession {
    if (!this.session) {
      throw new Error('InferenceEngine.init() must complete before inference.')
    }
    return this.session
  }
}
