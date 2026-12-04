import {
  INITIAL_ADAPTIVE_SNAPSHOT,
  type AdaptiveSnapshot,
} from './engine/AdaptiveController'
import { INITIAL_BANDWIDTH, type BandwidthSnapshot } from './engine/BandwidthEstimator'

export type BackendKind = 'webgpu' | 'wasm'

export type PipelineStatus = 'loading' | 'warming' | 'ready' | 'error'

/** User preference. The adaptive controller may still downshift `neural`. */
export type UpscaleMode = 'bicubic' | 'neural'

export type StageView = 'split' | 'source' | 'upscaled'

export interface ContentMetrics {
  inferredFrames: number
  bypassedFrames: number
  scaledFrames: number
  droppedFrames: number
  /** 0-1 share of analysed frames that skipped inference. */
  bypassRatio: number
  /** Percent of the last second spent in neural processing (GPU duty proxy). */
  neuralDutyPercent: number
  /** Mean luma delta vs. the reference frame (0-255). */
  meanDiff: number
}

export interface FrameMetrics {
  backend: BackendKind
  inferenceLatencyMs: number
  /** End-to-end processing time of the most recent presented frame. */
  frameTimeMs: number
  fps: number
  pooledMemoryMb: number
  zeroCopyCapture: boolean
  /** Frames stay on the GPU end to end (no CPU readback / putImageData). */
  gpuResident: boolean
  adaptive: AdaptiveSnapshot
  content: ContentMetrics
  bandwidth: BandwidthSnapshot
}

export const INITIAL_METRICS: FrameMetrics = {
  backend: 'wasm',
  inferenceLatencyMs: 0,
  frameTimeMs: 0,
  fps: 0,
  pooledMemoryMb: 0,
  zeroCopyCapture: false,
  gpuResident: false,
  adaptive: INITIAL_ADAPTIVE_SNAPSHOT,
  content: {
    inferredFrames: 0,
    bypassedFrames: 0,
    scaledFrames: 0,
    droppedFrames: 0,
    bypassRatio: 0,
    neuralDutyPercent: 0,
    meanDiff: 0,
  },
  bandwidth: INITIAL_BANDWIDTH,
}
