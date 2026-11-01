import type { Tensor } from 'onnxruntime-web'

import {
  INPUT_FLOAT_COUNT,
  INPUT_PLANE_SIZE,
  OUTPUT_FLOAT_COUNT,
  OUTPUT_HEIGHT,
  OUTPUT_PLANE_SIZE,
  OUTPUT_WIDTH,
} from '../config'

/**
 * Zero-GC memory pool for the live frame loop.
 *
 * Buffer flow (everything below is allocated ONCE in the constructor):
 *
 *   video ──capture──▶ slot.rgba (Uint8ClampedArray, 854×480×4)
 *                          │  fillInput(): LUT-normalise + de-interleave
 *                          ▼
 *                     slot.input (Float32Array, NCHW 1×3×480×854)
 *                          │  wrapped by ONE persistent ort.Tensor per slot
 *                          ▼
 *                     session.run()  ──▶  ORT output (runtime-owned)
 *                                              │  writeOutput()
 *                                              ▼
 *                     outputPixels (Uint8ClampedArray, 1708×960×4)
 *                          │  shared with ONE persistent ImageData
 *                          ▼
 *                     canvas.putImageData()   (also the bypass cache)
 *
 * The only per-frame allocation left is the output tensor ORT-web creates
 * for the readback: pre-allocated *CPU* outputs are not supported by
 * onnxruntime-web (only the gpu-buffer IO-binding path is), so we release it
 * immediately after `writeOutput` and never retain it.
 *
 * WebGPU tensor-binding safety:
 *  - A slot is `busy` from `acquire` until `release`; `acquire` never hands
 *    out a slot ORT might still be reading from.
 *  - The input Tensor is created once per slot and must NOT be `dispose()`d
 *    between runs (that drops its backing array); only `dispose()` here does.
 *  - ArrayBuffers can be detached (transferred to a worker, or by ORT's
 *    proxy mode). A detached buffer reports length 0, so `acquire` validates
 *    lengths and transparently rebuilds a broken slot instead of feeding
 *    ORT an empty tensor.
 */

export type TensorFactory = (data: Float32Array) => Tensor

export interface FrameSlot {
  readonly id: number
  rgba: Uint8ClampedArray
  input: Float32Array
  /** Persistent tensor view over `input`; null until `bindTensors`. */
  tensor: Tensor | null
  busy: boolean
}

const CAPTURE_BYTES = INPUT_PLANE_SIZE * 4

export class FrameBufferPool {
  public readonly outputPixels: Uint8ClampedArray<ArrayBuffer>
  public readonly outputImage: ImageData
  /** Frames that wanted a slot but found the pool exhausted. */
  public acquireMisses = 0
  /** Slots rebuilt because a buffer was detached. */
  public repairs = 0

  private readonly slots: FrameSlot[] = []
  private tensorFactory: TensorFactory | null = null
  private outputValid = false

  /** byte (0-255) → float (0-1); removes a divide from the per-pixel loop. */
  private readonly normalizeLut = new Float32Array(256)

  public constructor(slotCount = 1) {
    for (let i = 0; i < 256; i += 1) {
      this.normalizeLut[i] = i / 255
    }

    for (let id = 0; id < slotCount; id += 1) {
      this.slots.push({
        id,
        rgba: new Uint8ClampedArray(CAPTURE_BYTES),
        input: new Float32Array(INPUT_FLOAT_COUNT),
        tensor: null,
        busy: false,
      })
    }

    this.outputPixels = new Uint8ClampedArray(OUTPUT_PLANE_SIZE * 4)
    this.outputPixels.fill(255) // alpha stays 255 forever; only RGB is rewritten
    this.outputImage = new ImageData(this.outputPixels, OUTPUT_WIDTH, OUTPUT_HEIGHT)
  }

  /** Total bytes held by the pool. */
  public get byteLength(): number {
    return (
      this.slots.length * (CAPTURE_BYTES + INPUT_FLOAT_COUNT * Float32Array.BYTES_PER_ELEMENT) +
      this.outputPixels.byteLength
    )
  }

  /** True once a neural frame has been written and can serve as the cache. */
  public get hasOutput(): boolean {
    return this.outputValid
  }

  /** Creates the persistent per-slot tensors. Call once the runtime is ready. */
  public bindTensors(factory: TensorFactory): void {
    this.tensorFactory = factory
    for (const slot of this.slots) {
      slot.tensor = factory(slot.input)
    }
  }

  public acquire(): FrameSlot | null {
    for (const slot of this.slots) {
      if (slot.busy) continue
      this.repairIfDetached(slot)
      slot.busy = true
      return slot
    }
    this.acquireMisses += 1
    return null
  }

  public release(slot: FrameSlot): void {
    slot.busy = false
  }

  /** RGBA → normalised planar RGB, written in place into the slot's tensor data. */
  public fillInput(slot: FrameSlot): void {
    const { rgba, input } = slot
    const lut = this.normalizeLut
    const g = INPUT_PLANE_SIZE
    const b = INPUT_PLANE_SIZE * 2
    for (let p = 0, i = 0; p < INPUT_PLANE_SIZE; p += 1, i += 4) {
      input[p] = lut[rgba[i]]
      input[g + p] = lut[rgba[i + 1]]
      input[b + p] = lut[rgba[i + 2]]
    }
  }

  /**
   * Planar float RGB → interleaved RGBA, in place into the pooled ImageData.
   * Uint8ClampedArray stores already round and saturate (NaN → 0), so no
   * explicit clamp is needed in the hot loop.
   */
  public writeOutput(nchw: Float32Array): void {
    if (nchw.length !== OUTPUT_FLOAT_COUNT) {
      throw new Error(
        `Unexpected output length ${nchw.length}; expected ${OUTPUT_FLOAT_COUNT}.`,
      )
    }
    const px = this.outputPixels
    const g = OUTPUT_PLANE_SIZE
    const b = OUTPUT_PLANE_SIZE * 2
    for (let p = 0, i = 0; p < OUTPUT_PLANE_SIZE; p += 1, i += 4) {
      px[i] = nchw[p] * 255
      px[i + 1] = nchw[g + p] * 255
      px[i + 2] = nchw[b + p] * 255
    }
    this.outputValid = true
  }

  /** The cached output no longer matches anything on screen worth reusing. */
  public invalidateOutput(): void {
    this.outputValid = false
  }

  public dispose(): void {
    for (const slot of this.slots) {
      // Tensor.dispose() on a CPU tensor only drops its reference to `input`.
      slot.tensor?.dispose()
      slot.tensor = null
      slot.busy = true // poison: nothing may be acquired after disposal
    }
    this.tensorFactory = null
    this.outputValid = false
  }

  private repairIfDetached(slot: FrameSlot): void {
    const intact =
      slot.rgba.length === CAPTURE_BYTES && slot.input.length === INPUT_FLOAT_COUNT
    if (intact) return

    slot.rgba = new Uint8ClampedArray(CAPTURE_BYTES)
    slot.input = new Float32Array(INPUT_FLOAT_COUNT)
    slot.tensor = this.tensorFactory ? this.tensorFactory(slot.input) : null
    this.repairs += 1
  }
}
