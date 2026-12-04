// Hardware probes: peak maths and memory rates, per-pass GPU time, and shader
// variants. The product runner is left untouched; variants rewrite it on the fly.
import { SRRunner } from './sr-runner.js'
import { testPattern, outputTarget, pct } from './bench-core.js'
import { toF16, fusedWGSL } from './gpu-variants.js'

const W = 854, H = 480
const r2 = (v) => +v.toFixed(2)
const med = (a) => pct(a, 0.5)
const out = document.getElementById('out')
const result = {}
const show = () => { out.textContent = JSON.stringify(result, null, 1); window.__hw = result }

const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
const want = ['timestamp-query', 'shader-f16', 'subgroups'].filter((f) => adapter.features.has(f))
const L = adapter.limits
const device = await adapter.requestDevice({
  requiredFeatures: want,
  requiredLimits: { maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup },
})
const errors = []
device.onuncapturederror = (e) => errors.push(e.error.message.slice(0, 300))
result.errors = errors
result.gpu = {
  vendor: adapter.info.vendor, architecture: adapter.info.architecture, features: want,
  subgroup: [adapter.info.subgroupMinSize, adapter.info.subgroupMaxSize],
  workgroupStorageKB: L.maxComputeWorkgroupStorageSize / 1024, maxInvocations: L.maxComputeInvocationsPerWorkgroup,
}
show()

// ---- GPU timestamps -------------------------------------------------------
const MAXQ = 64
const qs = device.createQuerySet({ type: 'timestamp', count: MAXQ })
const qbuf = device.createBuffer({ size: MAXQ * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
const qread = device.createBuffer({ size: MAXQ * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
const writes = (i) => ({ querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 })
async function readPasses(encoder, n) {
  encoder.resolveQuerySet(qs, 0, 2 * n, qbuf, 0)
  encoder.copyBufferToBuffer(qbuf, 0, qread, 0, 16 * n)
  device.queue.submit([encoder.finish()])
  await qread.mapAsync(GPUMapMode.READ)
  const t = new BigUint64Array(qread.getMappedRange().slice(0))
  qread.unmap()
  const ms = (a, b) => Number(t[b] - t[a]) / 1e6
  return { passes: Array.from({ length: n }, (_, i) => ms(2 * i, 2 * i + 1)), total: ms(0, 2 * n - 1) }
}

// ---- 1. What can this GPU do at best? --------------------------------------
async function kernel(code, buffers, groups, repeats) {
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) })
  const times = []
  for (let i = 0; i < 12; i++) {
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass({ timestampWrites: writes(0) })
    pass.setPipeline(pipeline); pass.setBindGroup(0, bg)
    for (let k = 0; k < repeats; k++) pass.dispatchWorkgroups(groups)
    pass.end()
    const { total } = await readPasses(enc, 1)
    if (i >= 3) times.push(total)
  }
  return med(times)
}
const storage = (size) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE })

async function peakMaths(type) {
  const threads = 1 << 18, iters = 1024, chains = 8
  const names = 'abcdefgh'.split('')
  const code = `${type === 'f16' ? 'enable f16;' : ''}
alias V = vec4<${type}>;
@group(0) @binding(0) var<storage, read_write> buf: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let m = V(buf[0] * 0.0 + 0.999); let k = V(buf[1] + 0.001);
  ${names.map((n, i) => `var ${n} = V(buf[id.x] + ${i}.5);`).join(' ')}
  for (var i = 0u; i < ${iters}u; i++) { ${names.map((n) => `${n} = ${n} * m + k;`).join(' ')} }
  buf[id.x] = vec4f(${names.join(' + ')});
}`
  const buf = storage(threads * 16)
  const ms = await kernel(code, [buf], threads / 64, 1)
  buf.destroy()
  return r2((threads * iters * chains * 4 * 2) / (ms / 1000) / 1e12)
}

async function copyRate() {
  const n = 1 << 21, repeats = 8
  const src = storage(n * 16), dst = storage(n * 16)
  const ms = await kernel(`
@group(0) @binding(0) var<storage, read> a: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> b: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { b[id.x] = a[id.x]; }`, [src, dst], n / 64, repeats)
  src.destroy(); dst.destroy()
  return r2((n * 16 * 2 * repeats) / (ms / 1000) / 1e9)
}

result.peak = { teraflopsF32: await peakMaths('f32') }
if (want.includes('shader-f16')) result.peak.teraflopsF16 = await peakMaths('f16')
result.peak.copyGBps = await copyRate()
show()

// ---- 2. Runner variants ----------------------------------------------------
const models = await (await fetch('./data/models.json')).json()
const model = models.rgb_d56
const source = testPattern(device).createView()
const target = outputTarget(device)

async function build({ wg = [8, 8], f16 = false, onePass = false }) {
  const proxy = new Proxy(device, {
    get(t, key) {
      if (key === 'createShaderModule') {
        return ({ code }) => {
          let c = code.replace('@workgroup_size(8, 8)', `@workgroup_size(${wg[0]}, ${wg[1]})`)
          if (f16 && c.includes('var src: texture_2d_array')) c = toF16(c)
          return t.createShaderModule({ code: c })
        }
      }
      return typeof t[key] === 'function' ? t[key].bind(t) : t[key]
    },
  })
  const runner = await SRRunner.create(proxy, model, { width: W, height: H })
  const groups = [Math.ceil(W / wg[0]), Math.ceil(H / wg[1])]
  // Wraps the encoder to fix dispatch counts, add timestamps or merge passes.
  const encode = (enc, timed) => {
    let n = 0, shared = null
    const stamp = () => (timed ? { timestampWrites: writes(n++) } : {})
    const facade = (pass, end) => ({
      setPipeline: (p) => pass.setPipeline(p), setBindGroup: (i, g) => pass.setBindGroup(i, g),
      dispatchWorkgroups: () => pass.dispatchWorkgroups(...groups), draw: (c) => pass.draw(c), end,
    })
    runner.encode({
      beginComputePass: () => {
        if (!onePass) { const p = enc.beginComputePass(stamp()); return facade(p, () => p.end()) }
        shared ??= enc.beginComputePass(stamp())
        return facade(shared, () => {})
      },
      beginRenderPass: (d) => {
        shared?.end(); shared = null
        const p = enc.beginRenderPass({ ...d, ...stamp() })
        return facade(p, () => p.end())
      },
    }, source, target.createView())
    return n
  }
  const gpuFrame = async () => {
    const enc = device.createCommandEncoder()
    const n = encode(enc, true)
    return readPasses(enc, n)
  }
  const plain = () => { const enc = device.createCommandEncoder(); encode(enc, false); device.queue.submit([enc.finish()]) }
  return { runner, gpuFrame, plain }
}

async function fuse(v, f16) {
  const code = fusedWGSL(model.layers[0], model.layers[1])
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto', compute: { module: device.createShaderModule({ code: f16 ? toF16(code) : code }), entryPoint: 'main' },
  })
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: v.runner.views[0] }, { binding: 1, resource: v.runner.views[2] }],
  })
  v.runner.convs = [pipeline, ...v.runner.convs.slice(2)]
  v.runner.convGroups = [group, ...v.runner.convGroups.slice(2)]
  return v
}

async function pixels(v) {
  v.plain()
  const bytesPerRow = Math.ceil((W * 8) / 256) * 256
  const buf = device.createBuffer({ size: bytesPerRow * H * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  const enc = device.createCommandEncoder()
  enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow }, [W * 2, H * 2])
  device.queue.submit([enc.finish()])
  await buf.mapAsync(GPUMapMode.READ)
  const copy = new Uint8Array(buf.getMappedRange().slice(0))
  buf.destroy()
  return copy
}

const variants = {
  'baseline 8x8': {},
  '4x4': { wg: [4, 4] },
  '16x8': { wg: [16, 8] },
  '16x16': { wg: [16, 16] },
  '32x4': { wg: [32, 4] },
  'one compute pass': { onePass: true },
  ...(want.includes('shader-f16') ? { 'f16 maths': { f16: true }, 'f16 + one pass': { f16: true, onePass: true } } : {}),
}
const built = {}
for (const [name, opts] of Object.entries(variants)) built[name] = await build(opts)

variants.fused = { fuse: true }
if (want.includes('shader-f16')) variants['fused + f16'] = { fuse: true, f16: true }
built.fused = await fuse(await build({}), false)
if (want.includes('shader-f16')) built['fused + f16'] = await fuse(await build({ f16: true }), true)
const reference = await pixels(built['baseline 8x8'])
const rows = Object.fromEntries(Object.keys(variants).map((n) => [n, { gpu: [], wall: [] }]))
const layers = [], fusedFirst = []
for (let round = 0; round < 5; round++) {
  const order = Object.keys(variants)
  if (round % 2) order.reverse()
  for (const name of order) {
    const v = built[name]
    for (let i = 0; i < 30; i++) {
      const t = await v.gpuFrame()
      if (i >= 6) {
        rows[name].gpu.push(t.total)
        if (name === 'baseline 8x8') layers.push(t.passes)
        if (name === 'fused') fusedFirst.push(t.passes[1])
      }
    }
    for (let i = 0; i < 30; i++) {
      const t0 = performance.now(); v.plain(); await device.queue.onSubmittedWorkDone()
      if (i >= 6) rows[name].wall.push(performance.now() - t0)
    }
  }
  result.round = round + 1; show()
}
result.fusion = { separateMs: r2(med(layers.map((p) => p[1] + p[2]))), fusedMs: r2(med(fusedFirst)) }
result.variants = {}
for (const [name, v] of Object.entries(built)) {
  const got = await pixels(v)
  let max = 0
  for (let i = 0; i < got.length; i++) max = Math.max(max, Math.abs(got[i] - reference[i]))
  result.variants[name] = { gpuMs: r2(med(rows[name].gpu)), wallMs: r2(med(rows[name].wall)), maxPixelDiff: max }
}

// ---- 3. Where the time goes (baseline) --------------------------------------
const chain = [model.cin, ...model.layers.map((l) => l.cout)]
const slices = (c) => Math.ceil(c / 4)
result.passes = layers[0].map((_, i) => {
  const ms = r2(layers.reduce((s, p) => s + p[i], 0) / layers.length)
  const layer = model.layers[i - 1]
  if (!layer) return { pass: i === 0 ? 'input' : 'draw', ms }
  const { cin, cout, k } = layer
  const gflop = (2 * cin * cout * k * k * W * H) / 1e9
  const readMB = (k * k * slices(chain[i - 1]) * 8 * W * H) / 1e6
  const writeMB = (slices(cout) * 8 * W * H) / 1e6
  return { pass: `conv ${k}x${k} ${cin}->${cout}`, ms, gflop: r2(gflop), teraflops: r2(gflop / ms), logicalReadMB: Math.round(readMB), writeMB: Math.round(writeMB) }
})
show()

// ---- 4. Paced like real video, and several frames in flight ----------------
const base = built['baseline 8x8']
const paced = []
for (let i = 0; i < 100; i++) {
  await new Promise((r) => setTimeout(r, 33))
  const t = await base.gpuFrame()
  if (i >= 10) paced.push(t.total)
}
result.pacedAt30fps = { gpuMs: r2(med(paced)), visibility: document.visibilityState }
show()
result.inFlight = {}
for (const depth of [1, 2, 3, 1, 2, 3]) {
  const queue = [], lat = []
  const start = performance.now()
  for (let i = 0; i < 150; i++) {
    const t0 = performance.now(); base.plain()
    queue.push(device.queue.onSubmittedWorkDone().then(() => lat.push(performance.now() - t0)))
    if (queue.length >= depth) await queue.shift()
  }
  await Promise.all(queue)
  const fps = 150 / ((performance.now() - start) / 1000)
  ;(result.inFlight[depth] ??= []).push({ fps: Math.round(fps), latencyMs: r2(med(lat)) })
  show()
}
result.done = true
show()
