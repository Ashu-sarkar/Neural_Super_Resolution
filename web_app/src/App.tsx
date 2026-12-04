import { useCallback, useEffect, useState } from 'react'

import { resolveAssetUrl } from './assets'
import { MetricsPanel } from './components/MetricsPanel'
import { VideoPlayer } from './components/VideoPlayer'
import { InferenceEngine } from './engine/InferenceEngine'
import {
  INITIAL_METRICS,
  type FrameMetrics,
  type PipelineStatus,
} from './types'

const STATUS_COPY: Record<
  PipelineStatus,
  { eyebrow: string; title: string; description: string }
> = {
  loading: {
    eyebrow: 'Initializing',
    title: 'Loading neural model',
    description: 'Preparing ONNX Runtime and selecting the fastest available backend.',
  },
  warming: {
    eyebrow: 'Compiling',
    title: 'Warming the GPU pipeline',
    description: 'Running a zero-frame pass to compile and cache WebGPU shaders.',
  },
  ready: {
    eyebrow: 'Pipeline online',
    title: 'Real-time ×2 reconstruction',
    description: 'FastSR is processing frames locally in your browser.',
  },
  error: {
    eyebrow: 'Initialization failed',
    title: 'Pipeline unavailable',
    description: 'The model or both execution backends could not be loaded.',
  },
}

// `?video=local/clip.mp4` plays another clip from `public/` (default: the sample).
const videoParam = new URLSearchParams(window.location.search).get('video')
const VIDEO_SRC = videoParam ? resolveAssetUrl(videoParam) : undefined

function App() {
  // `?pipeline=cpu` forces the CPU-staged baseline for A/B latency comparisons.
  const [engine] = useState(
    () =>
      new InferenceEngine({
        gpuResident: new URLSearchParams(window.location.search).get('pipeline') !== 'cpu',
      }),
  )
  const [status, setStatus] = useState<PipelineStatus>('loading')
  const [error, setError] = useState<string | null>(null)
  const [metrics, setMetrics] = useState<FrameMetrics>(INITIAL_METRICS)

  useEffect(() => {
    let active = true

    const initialize = async () => {
      try {
        await engine.init()
        if (!active) return
        setMetrics((current) => ({ ...current, backend: engine.backend }))
        setStatus('warming')
        await engine.warmup()
        if (!active) return
        setMetrics((current) => ({ ...current, backend: engine.backend }))
        setStatus('ready')
      } catch (reason) {
        if (!active) return
        setError(
          reason instanceof Error
            ? reason.message
            : 'An unknown initialization error occurred.',
        )
        setStatus('error')
      }
    }

    void initialize()
    return () => {
      active = false
      engine.dispose()
    }
  }, [engine])

  const handleMetrics = useCallback((nextMetrics: FrameMetrics) => {
    setMetrics(nextMetrics)
  }, [])

  const copy = STATUS_COPY[status]

  return (
    <main className="relative min-h-screen overflow-hidden bg-[#070b12] text-slate-100">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-[520px] bg-[radial-gradient(circle_at_50%_-20%,rgba(34,211,238,0.16),transparent_60%)]" />
      <div className="pointer-events-none absolute inset-0 bg-[linear-gradient(rgba(255,255,255,0.018)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.018)_1px,transparent_1px)] bg-[size:64px_64px]" />

      <div className="relative mx-auto max-w-[1500px] px-4 py-6 sm:px-8 lg:px-10 lg:py-8">
        <header className="mb-10 flex items-start justify-between gap-6">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-xl border border-cyan-300/20 bg-cyan-400/10 shadow-[inset_0_0_18px_rgba(34,211,238,0.08)]">
              <span className="font-mono text-sm font-black text-cyan-300">2×</span>
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-white">
                Neural Super Resolution
              </h1>
              <p className="text-[10px] uppercase tracking-[0.2em] text-slate-500">
                Browser compute lab
              </p>
            </div>
          </div>
          <div className="hidden items-center gap-2 rounded-full border border-white/8 bg-white/[0.03] px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400 sm:flex">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                status === 'ready'
                  ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                  : status === 'error'
                    ? 'bg-red-400'
                    : 'animate-pulse bg-amber-300'
              }`}
            />
            Local processing
          </div>
        </header>

        <section className="mb-8 max-w-3xl">
          <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.28em] text-cyan-400">
            {copy.eyebrow}
          </p>
          <h2 className="text-3xl font-semibold tracking-[-0.035em] text-white sm:text-5xl">
            {copy.title}
          </h2>
          <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400 sm:text-base">
            {copy.description}
          </p>
          {error && (
            <p className="mt-4 rounded-lg border border-red-400/20 bg-red-400/10 px-4 py-3 text-sm text-red-200">
              {error}
            </p>
          )}
        </section>

        <div className="relative">
          <VideoPlayer
            engine={engine}
            src={VIDEO_SRC}
            ready={status === 'ready'}
            adaptive={metrics.adaptive}
            onMetrics={handleMetrics}
          />

          {(status === 'loading' || status === 'warming') && (
            <div className="absolute inset-0 z-40 grid min-h-80 place-items-center rounded-2xl border border-white/10 bg-slate-950/80 backdrop-blur-md">
              <div className="text-center">
                <div className="mx-auto mb-4 h-8 w-8 animate-spin rounded-full border-2 border-slate-700 border-t-cyan-300" />
                <p className="text-sm font-semibold text-white">{copy.title}</p>
                <p className="mt-1 text-xs text-slate-500">
                  {status === 'warming'
                    ? 'First pass may take a moment'
                    : 'Fetching model weights'}
                </p>
              </div>
            </div>
          )}
        </div>

        <MetricsPanel metrics={metrics} />

        <footer className="mt-5 flex flex-col gap-2 text-[10px] uppercase tracking-[0.16em] text-slate-600 sm:flex-row sm:items-center sm:justify-between">
          <span>ONNX Runtime Web · FastSR FP16 · 854 × 480 input</span>
          <span>Frames never leave this device</span>
        </footer>
      </div>
    </main>
  )
}

export default App
