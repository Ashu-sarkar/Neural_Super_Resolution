// UI for the single-file GPU benchmark (bundled by build.mjs).
const $ = (id) => document.getElementById(id)
const report = { results: {} }
const draw = () => { $('out').textContent = JSON.stringify(report, null, 1) }
const BUDGET = 1000 / 30
let gpu

async function setup() {
  if (!gpu) { gpu = await openDevice(); report.device = gpu.info }
  return gpu.device
}
const guard = (button, fn) => button.addEventListener('click', async () => {
  document.querySelectorAll('button').forEach((b) => { b.disabled = true })
  try { await fn(await setup()) } catch (e) { report.error = String(e.message ?? e) }
  document.querySelectorAll('button').forEach((b) => { b.disabled = false })
  draw()
})

function frameFor(device, runner, source, target) {
  return () => {
    const encoder = device.createCommandEncoder()
    runner.encode(encoder, source, target.createView())
    device.queue.submit([encoder.finish()])
  }
}

guard($('run'), async (device) => {
  const source = testPattern(device).createView()
  const target = outputTarget(device)
  for (const name of Object.keys(MODELS)) {
    $('status').textContent = `Timing ${name}...`
    try {
      const t = performance.now()
      const runner = await SRRunner.create(device, MODELS[name])
      const compileMs = Math.round(performance.now() - t)
      const timing = await timeFrames(device, frameFor(device, runner, source, target), { count: 40 })
      report.results[name] = { ...timing, compileMs, fits30fps: timing.p95 <= BUDGET }
      runner.destroy()
    } catch (e) { report.results[name] = { error: String(e.message ?? e).slice(0, 200) } }
    draw()
  }
  $('status').textContent = 'Done.'
})

guard($('heat'), async (device) => {
  const name = $('model').value
  const runner = await SRRunner.create(device, MODELS[name])
  const frame = frameFor(device, runner, testPattern(device).createView(), outputTarget(device))
  report.sustained = { name, ...(await sustain(device, frame, 180, (s) => { $('status').textContent = `Heat test ${s.toFixed(0)} / 180 s` })) }
  runner.destroy()
  $('status').textContent = 'Done.'
})

guard($('play'), async (device) => {
  const file = $('file').files[0]
  if (!file) throw new Error('Choose a video file first.')
  const name = $('model').value
  const video = $('video')
  video.src = URL.createObjectURL(file)
  video.muted = true
  video.playsInline = true
  await video.play()
  const width = Math.min(video.videoWidth, 854), height = Math.min(video.videoHeight, 480)
  const canvas = $('canvas')
  canvas.width = width * 2
  canvas.height = height * 2
  const context = canvas.getContext('webgpu')
  const format = navigator.gpu.getPreferredCanvasFormat()
  context.configure({ device, format, alphaMode: 'opaque' })
  const runner = await SRRunner.create(device, MODELS[name], { width, height, format, external: true })
  const times = []
  let shown = 0
  const start = performance.now()
  await new Promise((resolve) => {
    let busy = false
    const step = async () => {
      if (performance.now() - start > 20000 || video.ended) return resolve()
      video.requestVideoFrameCallback(step)
      if (busy) return
      busy = true
      const t = performance.now()
      const encoder = device.createCommandEncoder()
      runner.encode(encoder, device.importExternalTexture({ source: video }), context.getCurrentTexture().createView())
      device.queue.submit([encoder.finish()])
      await device.queue.onSubmittedWorkDone()
      times.push(performance.now() - t)
      shown++
      $('status').textContent = `${name}: ${times.at(-1).toFixed(1)} ms`
      busy = false
    }
    video.loop = true
    video.requestVideoFrameCallback(step)
  })
  report.playback = { name, input: `${width}x${height}`, fps: +(shown / 20).toFixed(1), p50: +pct(times, 0.5).toFixed(1), p95: +pct(times, 0.95).toFixed(1) }
  runner.destroy()
})

$('copy').addEventListener('click', () => navigator.clipboard.writeText($('out').textContent))
for (const name of Object.keys(MODELS)) $('model').add(new Option(name, name, false, name === 'y_d16'))
draw()
