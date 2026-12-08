// Times every stage of one upscaled video frame on the extension's runner:
// CPU work, each GPU pass (timestamp queries), waits, and the next refresh.
// Then compares data paths between CPU and GPU (zero-copy, GPU copy, CPU trip).
import { SRRunner } from './sr-runner.js'
import { pct } from './bench-core.js'

const q = new URLSearchParams(location.search)
const SRC = q.get('video') ?? '/local/test2.mp4'
const SECONDS = +(q.get('s') ?? 15)
const out = document.getElementById('out')
const R = {}
const show = (s) => { out.textContent = (s ? s + '\n' : '') + JSON.stringify(R, null, 1); window.__prof = R }
const r2 = (v) => +v.toFixed(2)
const stats = (a) => a.length ? { p50: r2(pct(a, 0.5)), p90: r2(pct(a, 0.9)), mean: r2(a.reduce((x, y) => x + y, 0) / a.length) } : null
const nextFrame = () => new Promise(requestAnimationFrame)

const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'].filter((f) => adapter.features.has(f)) })
R.gpu = { vendor: adapter.info.vendor, architecture: adapter.info.architecture, features: [...adapter.features].sort() }
const model = (await (await fetch('./data/models.json')).json()).rgb_d56

const video = Object.assign(document.createElement('video'), { src: SRC, muted: true, playsInline: true, preload: 'auto' })
await new Promise((ok, bad) => { video.onloadeddata = ok; video.onerror = () => bad(new Error('video load failed')) })
const W = video.videoWidth, H = video.videoHeight
R.video = { src: SRC, size: `${W}x${H}`, out: `${2 * W}x${2 * H}`, refreshHz: null }

const canvas = document.getElementById('c')
Object.assign(canvas, { width: 2 * W, height: 2 * H })
const ctx = canvas.getContext('webgpu')
const format = navigator.gpu.getPreferredCanvasFormat()
ctx.configure({ device, format, alphaMode: 'opaque' })
const runner = await SRRunner.create(device, model, { width: W, height: H, format, external: true })

// ---- timestamps: one begin/end pair per pass, read back after the frame ----
const PASS = ['input: video → texture', 'conv1 5×5 3→56', 'conv2 1×1 56→12', 'conv3 3×3', 'conv4 3×3', 'conv5 3×3', 'conv6 3×3 (tail)', 'output: shuffle + residual + draw']
const N = PASS.length
const qs = device.createQuerySet({ type: 'timestamp', count: 2 * N })
const qbuf = device.createBuffer({ size: 16 * N, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
const qread = device.createBuffer({ size: 16 * N, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
const stamped = (enc) => {
  let n = 0
  const tw = () => ({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * n, endOfPassWriteIndex: 2 * n++ + 1 } })
  return { beginComputePass: (d) => enc.beginComputePass({ ...d, ...tw() }), beginRenderPass: (d) => enc.beginRenderPass({ ...d, ...tw() }) }
}
async function readStamps() {
  await qread.mapAsync(GPUMapMode.READ)
  const t = new BigUint64Array(qread.getMappedRange().slice(0)); qread.unmap()
  const ms = (a, b) => Number(t[b] - t[a]) / 1e6
  return { passes: PASS.map((_, i) => ms(2 * i, 2 * i + 1)), span: ms(0, 2 * N - 1) }
}

// One frame: CPU stages timed with performance.now, GPU passes with timestamps.
async function frame(timed) {
  const s = {}
  let t = performance.now()
  const ext = device.importExternalTexture({ source: video })
  s.cpuImport = performance.now() - t; t = performance.now()
  const enc = device.createCommandEncoder()
  runner.encode(timed ? stamped(enc) : enc, ext, ctx.getCurrentTexture().createView())
  if (timed) { enc.resolveQuerySet(qs, 0, 2 * N, qbuf, 0); enc.copyBufferToBuffer(qbuf, 0, qread, 0, 16 * N) }
  const cb = enc.finish()
  s.cpuEncode = performance.now() - t; t = performance.now()
  device.queue.submit([cb])
  s.cpuSubmit = performance.now() - t; t = performance.now()
  await device.queue.onSubmittedWorkDone()
  s.submitToDone = performance.now() - t
  if (timed) Object.assign(s, await readStamps())
  return s
}

// ---- 1. Real playback, paced by the video's own frame callback --------------
async function playback(timed, seconds) {
  const rows = []
  let busy = false, skipped = 0, callbacks = 0
  video.currentTime = 0; await video.play()
  const t0 = performance.now()
  await new Promise((finish) => {
    const step = async (now, meta) => {
      if (performance.now() - t0 > seconds * 1000 || video.ended) return finish()
      video.requestVideoFrameCallback(step)
      callbacks++
      if (busy) { skipped++; return }
      busy = true
      const row = { lateBy: now - meta.presentationTime, start: performance.now() }
      Object.assign(row, await frame(timed))
      const gpuDone = performance.now()
      await nextFrame()
      row.toNextRefresh = performance.now() - gpuDone
      row.total = performance.now() - row.start
      rows.push(row); busy = false
    }
    video.requestVideoFrameCallback(step)
  })
  video.pause()
  const el = (performance.now() - t0) / 1000
  const pick = (k) => rows.map((r) => r[k]).filter((v) => v !== undefined)
  const res = {
    framesUpscaled: rows.length, videoFrames: callbacks, skippedBusy: skipped, upscaledPerSec: r2(rows.length / el),
    cpu: { 'frame callback fires after frame was ready': stats(pick('lateBy')), 'importExternalTexture': stats(pick('cpuImport')),
      'record commands': stats(pick('cpuEncode')), 'submit': stats(pick('cpuSubmit')) },
    'submit → GPU finished (wall)': stats(pick('submitToDone')),
    'GPU finished → next screen refresh': stats(pick('toNextRefresh')),
    'callback → refresh (our part)': stats(pick('total')),
  }
  if (timed) {
    res.gpuPasses = Object.fromEntries(PASS.map((n, i) => [n, stats(rows.map((r) => r.passes[i]))]))
    res['GPU busy, sum of passes'] = stats(rows.map((r) => r.passes.reduce((a, b) => a + b, 0)))
    res['GPU first start → last end'] = stats(pick('span'))
    res['waiting not on GPU work (submit→done − GPU span)'] = stats(rows.map((r) => r.submitToDone - r.span))
  }
  return res
}

// ---- 2. Same frame back to back (GPU kept busy, clocks up) ------------------
async function backToBack(count = 120) {
  video.currentTime = 2; await new Promise((ok) => (video.onseeked = ok))
  const rows = []
  for (let i = 0; i < count + 10; i++) { const s = await frame(true); if (i >= 10) rows.push(s) }
  return {
    gpuPasses: Object.fromEntries(PASS.map((n, i) => [n, stats(rows.map((r) => r.passes[i]))])),
    'GPU busy, sum of passes': stats(rows.map((r) => r.passes.reduce((a, b) => a + b, 0))),
    'submit → GPU finished (wall)': stats(rows.map((r) => r.submitToDone)),
  }
}

// ---- 3. Data paths between CPU and GPU, one frame, repeated ------------------
async function dataPaths(count = 40) {
  const time = async (fn) => { const a = []; for (let i = 0; i < count + 5; i++) { const t = performance.now(); await fn(); if (i >= 5) a.push(performance.now() - t) } return stats(a) }
  const res = {}
  // (a) zero-copy: wrap the decoded frame, sample it in a shader (what we ship)
  const inp = runner.inputPipeline
  const zero = async () => {
    const enc = device.createCommandEncoder()
    const p = enc.beginComputePass(); p.setPipeline(inp)
    p.setBindGroup(0, device.createBindGroup({ layout: inp.getBindGroupLayout(0), entries: [
      { binding: 0, resource: runner.sampler }, { binding: 1, resource: device.importExternalTexture({ source: video }) }, { binding: 2, resource: runner.views[0] }] }))
    p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8)); p.end()
    device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone()
  }
  res['in: zero-copy import + input shader'] = await time(zero)
  // (b) GPU copy: browser copies the frame into our own texture first
  const tex = device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT })
  res['in: GPU copy (copyExternalImageToTexture)'] = await time(async () => {
    device.queue.copyExternalImageToTexture({ source: video }, { texture: tex }, [W, H]); await device.queue.onSubmittedWorkDone()
  })
  // (c) CPU round trip: frame → CPU pixels → back up to the GPU
  const c2 = new OffscreenCanvas(W, H).getContext('2d', { willReadFrequently: true })
  let px
  res['in: CPU read (drawImage + getImageData)'] = await time(async () => { c2.drawImage(video, 0, 0); px = c2.getImageData(0, 0, W, H) })
  const f32 = new Float32Array(W * H * 3)
  res['in: CPU convert to float tensor'] = await time(async () => { const d = px.data; for (let i = 0, j = 0; i < d.length; i += 4, j++) { f32[j] = d[i] / 255; f32[j + W * H] = d[i + 1] / 255; f32[j + 2 * W * H] = d[i + 2] / 255 } })
  res['in: CPU → GPU upload (writeTexture)'] = await time(async () => {
    device.queue.writeTexture({ texture: tex }, px.data, { bytesPerRow: W * 4 }, [W, H]); await device.queue.onSubmittedWorkDone()
  })
  // Output side: the 2x result read back to the CPU, then drawn by a 2D canvas
  const big = device.createTexture({ size: [2 * W, 2 * H], format: 'rgba8unorm', usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT })
  const bpr = Math.ceil((2 * W * 4) / 256) * 256
  const rb = device.createBuffer({ size: bpr * 2 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  res['out: GPU → CPU readback of 2x frame'] = await time(async () => {
    const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: big }, { buffer: rb, bytesPerRow: bpr }, [2 * W, 2 * H])
    device.queue.submit([enc.finish()]); await rb.mapAsync(GPUMapMode.READ); rb.getMappedRange(); rb.unmap()
  })
  const c3 = new OffscreenCanvas(2 * W, 2 * H).getContext('2d')
  const img = new ImageData(2 * W, 2 * H)
  res['out: CPU draws it (putImageData)'] = await time(async () => { c3.putImageData(img, 0, 0) })
  res['sync: empty submit + wait for GPU done'] = await time(async () => { device.queue.submit([]); await device.queue.onSubmittedWorkDone() })
  tex.destroy(); big.destroy(); rb.destroy()
  return res
}

// refresh rate
{ const ts = []; for (let i = 0; i < 61; i++) ts.push(await nextFrame()); R.video.refreshHz = r2(1000 / pct(ts.slice(1).map((t, i) => t - ts[i]), 0.5)) }
show('1/4 playback with GPU timestamps…')
R.playbackTimed = await playback(true, SECONDS)
show('2/4 playback as shipped (no timestamps)…')
R.playbackPlain = await playback(false, SECONDS)
show('3/4 back to back…')
R.backToBack = await backToBack()
show('4/4 data paths…')
R.dataPaths = await dataPaths()
R.done = true
show('done')
