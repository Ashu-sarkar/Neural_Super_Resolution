import type * as OrtTypes from 'onnxruntime-web'

import { resolveAssetUrl } from '../assets'
import { INPUT_FLOAT_COUNT, INPUT_SHAPE, MODEL_PATH, ORT_WASM_DIR } from '../config'
import type { BackendKind } from '../types'

type OrtModule = typeof OrtTypes

export class InferenceEngine {
  private ort: OrtModule | null = null
  private session: OrtTypes.InferenceSession | null = null
  private running = false

  public backend: BackendKind = 'wasm'
  /** Wall time of the most recent `session.run`, excluding readback. */
  public lastLatencyMs = 0

  public async init(): Promise<void> {
    this.ort = await this.loadRuntime()
    this.ort.env.wasm.wasmPaths = resolveAssetUrl(ORT_WASM_DIR)
    this.ort.env.wasm.numThreads = 1
    this.ort.env.wasm.proxy = false // proxy mode would transfer (detach) pooled buffers

    if ('gpu' in navigator) {
      try {
        await this.createSession(['webgpu', 'wasm'])
        this.backend = 'webgpu'
        return
      } catch (error) {
        console.warn('WebGPU session creation failed; retrying with WASM.', error)
      }
    }

    await this.createSession(['wasm'])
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
      await this.createSession(['wasm'])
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
   * Runs one inference. The caller keeps ownership of `inputTensor` (it is
   * pooled and reused); the returned output tensor is runtime-owned and must
   * be `dispose()`d by the caller once its data has been consumed.
   *
   * The session is not re-entrant: overlapping `run` calls on one ORT session
   * corrupt its IO state, so a second concurrent call is rejected loudly.
   */
  public async infer(inputTensor: OrtTypes.Tensor): Promise<OrtTypes.Tensor> {
    const session = this.assertReady()
    if (this.running) {
      throw new Error('Inference already in flight; frames must not overlap.')
    }

    this.running = true
    const start = performance.now()
    try {
      const outputs = await session.run({
        [session.inputNames[0]]: inputTensor,
      })
      this.lastLatencyMs = performance.now() - start

      const output = outputs[session.outputNames[0]]
      if (!output || !('dims' in output)) {
        throw new Error('The model did not return a tensor output.')
      }
      return output as OrtTypes.Tensor
    } finally {
      this.running = false
    }
  }

  public dispose(): void {
    void this.session?.release()
    this.session = null
  }

  private async loadRuntime(): Promise<OrtModule> {
    try {
      return await import('onnxruntime-web/webgpu')
    } catch (error) {
      console.warn('The WebGPU runtime bundle could not load; using WASM.', error)
      return import('onnxruntime-web')
    }
  }

  private async createSession(
    executionProviders: Array<'webgpu' | 'wasm'>,
  ): Promise<void> {
    if (!this.ort) {
      throw new Error('ONNX Runtime has not been loaded.')
    }

    await this.session?.release()
    this.session = await this.ort.InferenceSession.create(
      resolveAssetUrl(MODEL_PATH),
      {
        executionProviders,
        graphOptimizationLevel: 'all',
      },
    )
  }

  /** Init-time only: allocating here is fine, it never runs in the frame loop. */
  private async runWarmupPass(): Promise<void> {
    if (!this.ort) {
      throw new Error('ONNX Runtime has not been loaded.')
    }

    const input = new this.ort.Tensor(
      'float32',
      new Float32Array(INPUT_FLOAT_COUNT),
      [...INPUT_SHAPE],
    )
    const output = await this.infer(input)
    output.dispose()
    input.dispose()
  }

  private assertReady(): OrtTypes.InferenceSession {
    if (!this.session) {
      throw new Error('InferenceEngine.init() must complete before inference.')
    }
    return this.session
  }
}
