// Content-script part of the extension prototype (bundled by build.mjs).
const MODEL = MODELS[DEFAULT_MODEL]
const button = document.createElement('button')
button.textContent = 'SR ×2: off'
button.style.cssText = 'position:fixed;right:12px;bottom:12px;z-index:2147483647;padding:8px 12px;border:0;border-radius:8px;background:#0e7490;color:#fff;font:12px system-ui;cursor:pointer'
let session = null

const largestVideo = () => [...document.querySelectorAll('video')]
  .filter((v) => v.videoWidth > 0)
  .sort((a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight)[0]

function stop(message) {
  if (session) {
    session.alive = false
    session.canvas.remove()
    session.runner?.destroy()
    session.device.destroy()
    session = null
  }
  button.textContent = message ?? 'SR ×2: off'
}

async function start() {
  const video = largestVideo()
  if (!video) return stop('SR: no video found')
  if (video.videoWidth > 960 || video.videoHeight > 540) return stop(`SR: source is already ${video.videoWidth}×${video.videoHeight}`)
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) return stop('SR: WebGPU unavailable')
  const device = await adapter.requestDevice()
  const canvas = document.createElement('canvas')
  const { videoWidth: width, videoHeight: height } = video
  canvas.width = width * 2
  canvas.height = height * 2
  canvas.style.cssText = 'position:fixed;pointer-events:none;z-index:2147483646;object-fit:contain'
  document.body.append(canvas)
  const context = canvas.getContext('webgpu')
  const format = navigator.gpu.getPreferredCanvasFormat()
  context.configure({ device, format, alphaMode: 'opaque' })
  const current = (session = { alive: true, canvas, device, frames: 0, ms: 0 })
  current.runner = await SRRunner.create(device, MODEL, { width, height, format, external: true })
  device.lost.then(() => { if (current.alive) stop('SR: GPU device lost') })

  // Ask for the next frame first, so GPU time never delays the request.
  // A frame that arrives while the GPU is still busy is skipped, not queued.
  let busy = false
  const step = async () => {
    if (!current.alive) return
    video.requestVideoFrameCallback(step)
    if (busy) return
    if (video.videoWidth !== width || video.videoHeight !== height) { stop(); return start() }
    const box = video.getBoundingClientRect()
    Object.assign(canvas.style, { left: `${box.left}px`, top: `${box.top}px`, width: `${box.width}px`, height: `${box.height}px` })
    try {
      busy = true
      const t = performance.now()
      const encoder = device.createCommandEncoder()
      current.runner.encode(encoder, device.importExternalTexture({ source: video }), context.getCurrentTexture().createView())
      device.queue.submit([encoder.finish()])
      await device.queue.onSubmittedWorkDone()
      if (!current.alive) return
      current.ms = performance.now() - t
      current.frames += 1
      button.textContent = `SR ×2: on · ${current.ms.toFixed(0)} ms`
      button.dataset.frames = String(current.frames)
    } catch (error) {
      // DRM-protected and cross-origin media cannot be read.
      return stop(`SR: cannot read this video (${error.name})`)
    } finally {
      busy = false
    }
  }
  video.requestVideoFrameCallback(step)
}

button.addEventListener('click', () => (session ? stop() : start().catch((e) => stop(`SR: ${e.message}`))))
document.body.append(button)
