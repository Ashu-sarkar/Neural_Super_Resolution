// Does 16-bit + fusion change picture quality? Renders real frames in the
// browser both ways and scores them against the originals.
import { SRRunner } from './sr-runner.js'
import { toF16, fusedWGSL } from './gpu-variants.js'

const W = 854, H = 480, OW = W * 2, OH = H * 2
const out = document.getElementById('out')
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
const device = await adapter.requestDevice({ requiredFeatures: ['shader-f16'] })
const errors = []
device.onuncapturederror = (e) => errors.push(e.error.message.slice(0, 300))
const model = (await (await fetch('./data/models.json')).json()).rgb_d56
const load = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer())
const lr = await load('./data/q_lr.bin'), hr = await load('./data/q_hr.bin')
const frames = lr.length / (W * H * 3)

const input = device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST })
const target = device.createTexture({ size: [OW, OH], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })
const source = input.createView()

const f16Device = new Proxy(device, {
  get(t, key) {
    if (key === 'createShaderModule') return ({ code }) => t.createShaderModule({ code: code.includes('var src: texture_2d_array') ? toF16(code) : code })
    return typeof t[key] === 'function' ? t[key].bind(t) : t[key]
  },
})
const baseline = await SRRunner.create(device, model)
const fast = await SRRunner.create(f16Device, model)
const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: toF16(fusedWGSL(model.layers[0], model.layers[1])) }), entryPoint: 'main' } })
const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: fast.views[0] }, { binding: 1, resource: fast.views[2] }] })
fast.convs = [pipeline, ...fast.convs.slice(2)]
fast.convGroups = [group, ...fast.convGroups.slice(2)]

const bytesPerRow = Math.ceil((OW * 4) / 256) * 256
const buf = device.createBuffer({ size: bytesPerRow * OH, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
async function render(runner) {
  const enc = device.createCommandEncoder()
  runner.encode(enc, source, target.createView())
  enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow }, [OW, OH])
  device.queue.submit([enc.finish()])
  await buf.mapAsync(GPUMapMode.READ)
  const copy = new Uint8Array(buf.getMappedRange().slice(0))
  buf.unmap()
  return copy
}
function psnr(img, f) {
  let se = 0, n = 0
  for (let y = 4; y < OH - 4; y++) for (let x = 4; x < OW - 4; x++) for (let c = 0; c < 3; c++) {
    const d = img[y * bytesPerRow + x * 4 + c] - hr[((f * OH + y) * OW + x) * 3 + c]
    se += d * d; n++
  }
  return 10 * Math.log10((255 * 255 * n) / se)
}

let base = 0, quick = 0, maxDiff = 0, differing = 0, total = 0
const rgba = new Uint8Array(W * H * 4)
for (let f = 0; f < frames; f++) {
  for (let i = 0; i < W * H; i++) { rgba.set(lr.subarray((f * W * H + i) * 3, (f * W * H + i) * 3 + 3), 4 * i); rgba[4 * i + 3] = 255 }
  device.queue.writeTexture({ texture: input }, rgba, { bytesPerRow: W * 4 }, [W, H])
  const a = await render(baseline), b = await render(fast)
  base += psnr(a, f); quick += psnr(b, f)
  for (let y = 0; y < OH; y++) for (let x = 0; x < OW * 4; x++) {
    const d = Math.abs(a[y * bytesPerRow + x] - b[y * bytesPerRow + x])
    if (d > maxDiff) maxDiff = d
    if (d) differing++
    total++
  }
  out.textContent = `frame ${f + 1}/${frames}`
}

// CPU cost of recording and submitting one frame.
const cpu = []
for (let i = 0; i < 100; i++) {
  const t = performance.now()
  const enc = device.createCommandEncoder()
  baseline.encode(enc, source, target.createView())
  device.queue.submit([enc.finish()])
  cpu.push(performance.now() - t)
  await device.queue.onSubmittedWorkDone()
}
cpu.sort((a, b) => a - b)


// Is 8-bit integer maths faster than 16-bit float on this GPU? Multiply-adds/s.
async function macRate(type) {
  const threads = 1 << 18, iters = 1024
  const names = 'abcdefgh'.split('')
  const body = type === 'int8'
    ? `${names.map((n, i) => `var ${n} = buf[id.x] + ${i}u;`).join(' ')} let k = buf[0];
  for (var i = 0u; i < ${iters}u; i++) { ${names.map((n) => `${n} = bitcast<u32>(dot4I8Packed(${n}, k));`).join(' ')} }
  buf[id.x] = ${names.join(' + ')};`
    : `let m = vec4h(0.999h); let k = vec4h(f16(buf[0]) * 0.001h);
  ${names.map((n, i) => `var ${n} = vec4h(f16(buf[id.x]) + ${i}.5h);`).join(' ')}
  for (var i = 0u; i < ${iters}u; i++) { ${names.map((n) => `${n} = ${n} * m + k;`).join(' ')} }
  let s = ${names.join(' + ')}; buf[id.x] = u32(s.x + s.y + s.z + s.w);`
  const code = `${type === 'f16' ? 'enable f16;' : ''}
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  ${body}
}`
  const p = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
  const b = device.createBuffer({ size: threads * 4, usage: GPUBufferUsage.STORAGE })
  const bg = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: b } }] })
  const times = []
  for (let i = 0; i < 15; i++) {
    const t = performance.now()
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(threads / 64); pass.end()
    device.queue.submit([enc.finish()])
    await device.queue.onSubmittedWorkDone()
    if (i >= 5) times.push(performance.now() - t)
  }
  times.sort((x, y) => x - y)
  return +((threads * iters * 8 * 4) / (times[5] / 1000) / 1e12).toFixed(2)
}
const int8Supported = navigator.gpu.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product') ?? false
const teraMacs = { f16: await macRate('f16'), int8: int8Supported ? await macRate('int8') : null }

const result = {
  done: true, frames, errors, teraMacs,
  psnrBaseline: +(base / frames).toFixed(3), psnrFast: +(quick / frames).toFixed(3),
  maxDiff, pctValuesDiffering: +((100 * differing) / total).toFixed(2),
  cpuMsPerFrame: { p50: +cpu[50].toFixed(2), p95: +cpu[95].toFixed(2) },
}
out.textContent = JSON.stringify(result, null, 1)
window.__q = result
