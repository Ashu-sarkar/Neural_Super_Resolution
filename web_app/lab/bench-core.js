// Timing shared by the dev page and the single-file GPU benchmark.
export const pct = (a, p) => [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))]
const round = (v) => +v.toFixed(1)

export async function openDevice() {
  if (!navigator.gpu) throw new Error('WebGPU is not available (needs HTTPS or localhost and a supported browser).')
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new Error('No WebGPU adapter.')
  const features = adapter.features.has('shader-f16') ? ['shader-f16'] : []
  const device = await adapter.requestDevice({ requiredFeatures: features })
  const i = adapter.info ?? {}
  return {
    device,
    info: { vendor: i.vendor, architecture: i.architecture, shaderF16: features.length > 0, ua: navigator.userAgent },
  }
}

/** A detailed synthetic frame, so the benchmark needs no assets. */
export function testPattern(device, width = 854, height = 480) {
  const canvas = new OffscreenCanvas(width, height)
  const g = canvas.getContext('2d')
  for (let i = 0; i < 900; i++) {
    g.fillStyle = `hsl(${(i * 47) % 360} 60% ${20 + ((i * 13) % 60)}%)`
    g.fillRect((i * 97) % width, (i * 53) % height, 4 + (i % 23), 4 + (i % 17))
  }
  const texture = device.createTexture({
    size: [width, height], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  })
  device.queue.copyExternalImageToTexture({ source: canvas }, { texture }, [width, height])
  return texture
}

export function outputTarget(device, width = 854, height = 480) {
  return device.createTexture({
    size: [width * 2, height * 2], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  })
}

/** One frame in flight: submit, wait for the GPU, record. */
export async function timeFrames(device, frame, { warmup = 8, count = 60 } = {}) {
  const times = []
  for (let i = 0; i < warmup + count; i++) {
    const t = performance.now()
    await frame()
    await device.queue.onSubmittedWorkDone()
    if (i >= warmup) times.push(performance.now() - t)
  }
  return { p50: round(pct(times, 0.5)), p95: round(pct(times, 0.95)) }
}

/** Back-to-back frames for `seconds`; compares the first and last windows (heat). */
export async function sustain(device, frame, seconds, onTick) {
  const samples = []
  const start = performance.now()
  while (performance.now() - start < seconds * 1000) {
    const t = performance.now()
    await frame()
    await device.queue.onSubmittedWorkDone()
    samples.push([t - start, performance.now() - t])
    if (samples.length % 30 === 0) onTick?.((performance.now() - start) / 1000)
  }
  const window = Math.min(15000, (seconds * 1000) / 3)
  const first = samples.filter(([t]) => t < window).map(([, d]) => d)
  const last = samples.filter(([t]) => t > seconds * 1000 - window).map(([, d]) => d)
  return { seconds, firstP50: round(pct(first, 0.5)), lastP50: round(pct(last, 0.5)), lastP95: round(pct(last, 0.95)) }
}
