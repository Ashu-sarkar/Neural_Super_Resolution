import {
  INPUT_HEIGHT,
  INPUT_WIDTH,
  OUTPUT_HALF_BYTES,
  OUTPUT_HEIGHT,
  OUTPUT_WIDTH,
} from '../config'
import type { LumaGrid } from './ContentAnalyzer'

/**
 * GPU-resident replacement for FrameCapture + FrameBufferPool + putImageData.
 *
 *   <video> ──importExternalTexture──▶ to_nchw (compute) ──▶ engine.gpuInputBuffer (FP16 NCHW)
 *      │                         └──▶ sample_luma (compute) ──▶ 25 KB readback ─▶ ContentAnalyzer
 *      │                                                                  │
 *      │                                 ORT WebGPU (FastSR, FP16 IO)  ◀───┘ changed?
 *      │                                          │ output tensor (GPUBuffer, FP16 NCHW)
 *      │                                          │ retained as the bypass cache until the
 *      │                                          ▼ next inference replaces it (no copy)
 *      │                                     fs_neural
 *      └────────── fs_scale (Catmull-Rom) ───▶ WebGPU canvas
 *
 * The only GPU→CPU transfer is the sparse luma grid used for change
 * detection; every frame-sized buffer stays on the device. All buffers and
 * pipelines are created once here; per frame we only create the bind groups
 * that reference the (necessarily per-frame) external texture.
 *
 * FP16 is written/read with pack2x16float / unpack2x16float, so the shaders
 * do not depend on the optional `shader-f16` WebGPU feature.
 */

/** A runtime-owned GPU output (an ORT tensor); the processor takes ownership. */
export interface GpuOutput {
  readonly gpuBuffer: GPUBuffer
  /**
   * `[1, 3, 2H, 2W]` (RGB planes) or `[1, 12, H, W]` (sub-pixel planes from a
   * model exported with `--gpu-subpixel`; the shuffle happens in fs_subpixel).
   */
  readonly dims: readonly number[]
  dispose(): void
}

const PREPROCESS_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_external;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> model_input: array<u32>;
@group(0) @binding(3) var<storage, read_write> luma: array<u32>;

const W: u32 = ${INPUT_WIDTH}u;
const H: u32 = ${INPUT_HEIGHT}u;
const HALF_PLANE: u32 = ${(INPUT_WIDTH * INPUT_HEIGHT) / 2}u;

override STRIDE: u32 = 8u;
override COLS: u32 = 1u;
override ROWS: u32 = 1u;

// Bilinear at texel centres: exact for a ${INPUT_WIDTH}x${INPUT_HEIGHT} source,
// a resample for any other source size.
fn fetch(x: u32, y: u32) -> vec3f {
  let uv = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(f32(W), f32(H));
  return clamp(textureSampleBaseClampToEdge(src, samp, uv).rgb, vec3f(0.0), vec3f(1.0));
}

// One thread per horizontal pixel pair -> one packed u32 per channel plane.
@compute @workgroup_size(16, 8)
fn to_nchw(@builtin(global_invocation_id) id: vec3u) {
  let x0 = id.x * 2u;
  let y = id.y;
  if (x0 >= W || y >= H) { return; }
  let a = fetch(x0, y);
  let b = fetch(x0 + 1u, y);
  let i = (y * W + x0) / 2u;
  model_input[i] = pack2x16float(vec2f(a.r, b.r));
  model_input[HALF_PLANE + i] = pack2x16float(vec2f(a.g, b.g));
  model_input[2u * HALF_PLANE + i] = pack2x16float(vec2f(a.b, b.b));
}

// Same sample points and integer luma as ContentAnalyzer's CPU path.
@compute @workgroup_size(64)
fn sample_luma(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= COLS * ROWS) { return; }
  let col = i % COLS;
  let row = i / COLS;
  let c = fetch(col * STRIDE + STRIDE / 2u, row * STRIDE + STRIDE / 2u);
  let q = vec3u(round(c * 255.0));
  luma[i] = (77u * q.r + 150u * q.g + 29u * q.b) >> 8u;
}
`

const PRESENT_WGSL = /* wgsl */ `
const OW: u32 = ${OUTPUT_WIDTH}u;
const OH: u32 = ${OUTPUT_HEIGHT}u;
const OUT_HALF_PLANE: u32 = ${(OUTPUT_WIDTH * OUTPUT_HEIGHT) / 2}u;

@vertex
fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
  var corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(corners[v], 0.0, 1.0);
}

// ---- Neural: 1:1 blit of the FP16 NCHW model output ----
@group(0) @binding(0) var<storage, read> sr: array<u32>;

fn channel(plane: u32, word: u32, odd: bool) -> f32 {
  let pair = unpack2x16float(sr[plane * OUT_HALF_PLANE + word]);
  return select(pair.x, pair.y, odd);
}

@fragment
fn fs_neural(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let lin = u32(pos.y) * OW + u32(pos.x);
  let word = lin / 2u;
  let odd = (lin & 1u) == 1u;
  let rgb = vec3f(channel(0u, word, odd), channel(1u, word, odd), channel(2u, word, odd));
  return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}

// ---- Neural, sub-pixel layout: PixelShuffle fused into the draw ----
// Model output is [12, H, W]: channel c*4 + dy*2 + dx holds colour c of the
// output pixel (2x+dx, 2y+dy) (PixelShuffle / DepthToSpace CRD ordering).
const IW: u32 = ${INPUT_WIDTH}u;
const IN_PLANE: u32 = ${INPUT_WIDTH * INPUT_HEIGHT}u;

fn subpixel(c: u32, x: u32, y: u32, sub: u32) -> f32 {
  let idx = (c * 4u + sub) * IN_PLANE + y * IW + x;
  let pair = unpack2x16float(sr[idx / 2u]);
  return select(pair.x, pair.y, (idx & 1u) == 1u);
}

@fragment
fn fs_subpixel(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let ox = u32(pos.x);
  let oy = u32(pos.y);
  let x = ox / 2u;
  let y = oy / 2u;
  let sub = (oy & 1u) * 2u + (ox & 1u);
  let rgb = vec3f(subpixel(0u, x, y, sub), subpixel(1u, x, y, sub), subpixel(2u, x, y, sub));
  return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}

// ---- Scale: Catmull-Rom bicubic straight from the video texture ----
@group(0) @binding(0) var vid: texture_external;

fn catmull_rom(t: f32) -> vec4f {
  let t2 = t * t;
  let t3 = t2 * t;
  return vec4f(
    -0.5 * t3 + t2 - 0.5 * t,
    1.5 * t3 - 2.5 * t2 + 1.0,
    -1.5 * t3 + 2.0 * t2 + 0.5 * t,
    0.5 * t3 - 0.5 * t2,
  );
}

@fragment
fn fs_scale(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let dims = textureDimensions(vid);
  let src = pos.xy * vec2f(dims) / vec2f(f32(OW), f32(OH)) - 0.5;
  let base = floor(src);
  let f = src - base;
  let wx = catmull_rom(f.x);
  let wy = catmull_rom(f.y);
  let max_coord = vec2i(dims) - 1;
  var acc = vec3f(0.0);
  for (var j = 0; j < 4; j += 1) {
    for (var i = 0; i < 4; i += 1) {
      let c = clamp(vec2i(base) + vec2i(i - 1, j - 1), vec2i(0), max_coord);
      acc += textureLoad(vid, vec2u(c)).rgb * (wx[i] * wy[j]);
    }
  }
  return vec4f(clamp(acc, vec3f(0.0), vec3f(1.0)), 1.0);
}
`

export class GpuFrameProcessor {
  private readonly device: GPUDevice
  private readonly context: GPUCanvasContext
  private readonly inputBuffer: GPUBuffer
  private readonly sampleCount: number

  private readonly sampler: GPUSampler
  private readonly toNchw: GPUComputePipeline
  private readonly sampleLuma: GPUComputePipeline
  private readonly neural: GPURenderPipeline
  private readonly neuralSubpixel: GPURenderPipeline
  private readonly scale: GPURenderPipeline

  private readonly lumaBuffer: GPUBuffer
  private readonly lumaReadback: GPUBuffer
  /** Latest model output, kept alive as the bypass cache. */
  private cached: GpuOutput | null = null
  private cachedBindGroup: GPUBindGroup | null = null
  private cachedPipeline: GPURenderPipeline | null = null

  private disposed = false

  public constructor(
    device: GPUDevice,
    canvas: HTMLCanvasElement,
    inputBuffer: GPUBuffer,
    grid: LumaGrid,
  ) {
    const context = canvas.getContext('webgpu')
    if (!context) {
      throw new Error('WebGPU canvas context is unavailable.')
    }
    canvas.width = OUTPUT_WIDTH
    canvas.height = OUTPUT_HEIGHT
    const format = navigator.gpu.getPreferredCanvasFormat()
    context.configure({ device, format, alphaMode: 'opaque' })

    this.device = device
    this.context = context
    this.inputBuffer = inputBuffer
    this.sampleCount = grid.cols * grid.rows

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' })

    const pre = device.createShaderModule({ label: 'sr-preprocess', code: PREPROCESS_WGSL })
    const constants = { STRIDE: grid.stride, COLS: grid.cols, ROWS: grid.rows }
    this.toNchw = device.createComputePipeline({
      label: 'to_nchw',
      layout: 'auto',
      compute: { module: pre, entryPoint: 'to_nchw', constants },
    })
    this.sampleLuma = device.createComputePipeline({
      label: 'sample_luma',
      layout: 'auto',
      compute: { module: pre, entryPoint: 'sample_luma', constants },
    })

    const present = device.createShaderModule({ label: 'sr-present', code: PRESENT_WGSL })
    const renderPipeline = (entryPoint: string): GPURenderPipeline =>
      device.createRenderPipeline({
        label: entryPoint,
        layout: 'auto',
        vertex: { module: present, entryPoint: 'vs' },
        fragment: { module: present, entryPoint, targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      })
    this.neural = renderPipeline('fs_neural')
    this.neuralSubpixel = renderPipeline('fs_subpixel')
    this.scale = renderPipeline('fs_scale')

    const lumaBytes = this.sampleCount * 4
    this.lumaBuffer = device.createBuffer({
      label: 'luma-grid',
      size: lumaBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    this.lumaReadback = device.createBuffer({
      label: 'luma-readback',
      size: lumaBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
  }

  /** True once a neural frame is held as the cache. */
  public get hasOutput(): boolean {
    return this.cached !== null
  }

  /** Device-side bytes held by this processor (model input buffer excluded). */
  public get byteLength(): number {
    return (this.cached ? OUTPUT_HALF_BYTES : 0) + this.sampleCount * 8
  }

  public invalidateOutput(): void {
    this.releaseCached()
  }

  /**
   * Converts the current video frame into the model input and the luma grid,
   * and queues the luma readback. MUST run synchronously in the task that
   * imports the frame: external textures expire when the task ends.
   */
  public encodeFrame(video: HTMLVideoElement): void {
    const device = this.device
    const source = device.importExternalTexture({ source: video })
    const encoder = device.createCommandEncoder({ label: 'sr-preprocess' })
    const pass = encoder.beginComputePass()

    pass.setPipeline(this.toNchw)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: this.toNchw.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: source },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: { buffer: this.inputBuffer } },
        ],
      }),
    )
    pass.dispatchWorkgroups(Math.ceil(INPUT_WIDTH / 2 / 16), Math.ceil(INPUT_HEIGHT / 8))

    pass.setPipeline(this.sampleLuma)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: this.sampleLuma.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: source },
          { binding: 1, resource: this.sampler },
          { binding: 3, resource: { buffer: this.lumaBuffer } },
        ],
      }),
    )
    pass.dispatchWorkgroups(Math.ceil(this.sampleCount / 64))
    pass.end()

    encoder.copyBufferToBuffer(this.lumaBuffer, 0, this.lumaReadback, 0, this.sampleCount * 4)
    device.queue.submit([encoder.finish()])
  }

  /**
   * Waits for the luma grid queued by `encodeFrame` and hands it to `use`.
   * The view is only valid during `consume` (the buffer is unmapped after).
   */
  public async readLuma<T>(consume: (luma: Uint32Array) => T): Promise<T> {
    await this.lumaReadback.mapAsync(GPUMapMode.READ)
    try {
      return consume(new Uint32Array(this.lumaReadback.getMappedRange()))
    } finally {
      this.lumaReadback.unmap()
    }
  }

  /**
   * Draws a fresh model output straight from its buffer and keeps it as the
   * new cache (taking ownership). The previous cached output is released;
   * draws that read it were submitted earlier, so queue order keeps any later
   * runtime reuse of that buffer safe.
   */
  public presentOutput(output: GpuOutput): void {
    if (this.disposed) {
      output.dispose()
      return
    }
    const channels = output.dims[1]
    const pipeline =
      channels === 12 ? this.neuralSubpixel : channels === 3 ? this.neural : null
    if (!pipeline) {
      output.dispose()
      throw new Error(`Unsupported model output shape [${output.dims.join(', ')}].`)
    }
    this.releaseCached()
    this.cached = output
    this.cachedPipeline = pipeline
    this.cachedBindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: output.gpuBuffer } }],
    })
    this.presentCached()
  }

  /** Redraws the cached upscale (e.g. after scaled frames overwrote the canvas). */
  public presentCached(): void {
    const bindGroup = this.cachedBindGroup
    const pipeline = this.cachedPipeline
    if (!bindGroup || !pipeline) return
    const encoder = this.device.createCommandEncoder({ label: 'sr-present-neural' })
    const pass = this.beginCanvasPass(encoder)
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.draw(3)
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  /** Bicubic ×2 straight from the video frame; no inference. */
  public presentScaled(video: HTMLVideoElement): void {
    const device = this.device
    const source = device.importExternalTexture({ source: video })
    const encoder = device.createCommandEncoder({ label: 'sr-present-scaled' })
    const pass = this.beginCanvasPass(encoder)
    pass.setPipeline(this.scale)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: this.scale.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: source }],
      }),
    )
    pass.draw(3)
    pass.end()
    device.queue.submit([encoder.finish()])
  }

  /** Resolves when every submitted command (ours and ORT's) has executed. */
  public settle(): Promise<void> {
    return this.device.queue.onSubmittedWorkDone()
  }

  public dispose(): void {
    if (this.disposed) return
    this.disposed = true
    this.releaseCached()
    this.lumaBuffer.destroy()
    this.lumaReadback.destroy()
    this.context.unconfigure()
  }

  private releaseCached(): void {
    this.cached?.dispose()
    this.cached = null
    this.cachedBindGroup = null
    this.cachedPipeline = null
  }

  private beginCanvasPass(encoder: GPUCommandEncoder): GPURenderPassEncoder {
    return encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    })
  }
}
