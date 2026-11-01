import { INPUT_HEIGHT, INPUT_WIDTH } from '../config'

/**
 * Copies the current video frame into a caller-owned RGBA buffer.
 *
 * Fast path: `VideoFrame.copyTo()` (WebCodecs) writes straight into the
 * pooled buffer, so nothing frame-sized is allocated. It requires the video
 * to already be INPUT_WIDTH × INPUT_HEIGHT (no resampling in copyTo).
 *
 * Fallback: draw onto a small 2D canvas and `getImageData()`. That path
 * allocates one ImageData per call (platform limitation: Canvas2D has no
 * "read into existing buffer" API), then copies into the pooled buffer.
 *
 * The fast path is probed lazily and permanently disabled on its first
 * failure (unsupported `format`, security error, size mismatch, ...).
 */

const ROW_BYTES = INPUT_WIDTH * 4

export class FrameCapture {
  private canvas: HTMLCanvasElement | null = null
  private context: CanvasRenderingContext2D | null = null
  private fastPathEnabled = typeof VideoFrame !== 'undefined'

  // Constant copyTo options, built once and reused for every frame.
  private readonly copyOptions: VideoFrameCopyToOptions = {
    format: 'RGBA',
    layout: [{ offset: 0, stride: ROW_BYTES }],
  }

  public get usingZeroCopyPath(): boolean {
    return this.fastPathEnabled
  }

  public async capture(video: HTMLVideoElement, target: Uint8ClampedArray): Promise<void> {
    if (
      this.fastPathEnabled &&
      video.videoWidth === INPUT_WIDTH &&
      video.videoHeight === INPUT_HEIGHT
    ) {
      try {
        await this.copyViaVideoFrame(video, target)
        return
      } catch (error) {
        console.warn('VideoFrame.copyTo unavailable; using canvas capture.', error)
        this.fastPathEnabled = false
      }
    }
    this.copyViaCanvas(video, target)
  }

  private async copyViaVideoFrame(
    video: HTMLVideoElement,
    target: Uint8ClampedArray,
  ): Promise<void> {
    const frame = new VideoFrame(video)
    try {
      await frame.copyTo(target, this.copyOptions)
    } finally {
      frame.close() // releases the decoder-owned surface immediately
    }
  }

  private copyViaCanvas(video: HTMLVideoElement, target: Uint8ClampedArray): void {
    if (!this.context) {
      this.canvas = document.createElement('canvas')
      this.canvas.width = INPUT_WIDTH
      this.canvas.height = INPUT_HEIGHT
      this.context = this.canvas.getContext('2d', {
        alpha: false,
        willReadFrequently: true,
      })
      if (!this.context) {
        throw new Error('Canvas2D is required for video frame capture.')
      }
    }
    this.context.drawImage(video, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
    target.set(this.context.getImageData(0, 0, INPUT_WIDTH, INPUT_HEIGHT).data)
  }
}
