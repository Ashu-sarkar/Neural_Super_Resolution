import { useEffect, useRef, useState, type ReactNode } from 'react'

import { resolveAssetUrl } from '../assets'
import {
  INPUT_HEIGHT,
  INPUT_WIDTH,
  OUTPUT_HEIGHT,
  OUTPUT_WIDTH,
  SAMPLE_VIDEO_PATH,
} from '../config'
import type { AdaptiveSnapshot } from '../engine/AdaptiveController'
import type { InferenceEngine } from '../engine/InferenceEngine'
import { PipelineCoordinator } from '../engine/PipelineCoordinator'
import type { FrameMetrics, StageView, UpscaleMode } from '../types'

interface VideoPlayerProps {
  engine: InferenceEngine
  ready: boolean
  adaptive: AdaptiveSnapshot
  onMetrics: (metrics: FrameMetrics) => void
  src?: string
}

/**
 * UI shell only. All per-frame work lives in `PipelineCoordinator`, whose
 * rAF loop runs outside React: this component mounts it, forwards user
 * preferences, and renders layout. It never calls setState per frame.
 */
export function VideoPlayer({
  engine,
  ready,
  adaptive,
  onMetrics,
  src = resolveAssetUrl(SAMPLE_VIDEO_PATH),
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const coordinatorRef = useRef<PipelineCoordinator | null>(null)

  const [mode, setMode] = useState<UpscaleMode>('neural')
  const [view, setView] = useState<StageView>('split')
  const [playbackBlocked, setPlaybackBlocked] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  // Mount / unmount the coordinator when the engine becomes ready.
  useEffect(() => {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!ready || !video || !canvas) return

    const coordinator = new PipelineCoordinator({
      video,
      canvas,
      engine,
      onMetrics,
      onNotice: setNotice,
    })

    coordinatorRef.current = coordinator
    // Telemetry lives in the coordinator rAF tick (outside React) so this
    // effect never adds per-frame work; start() opens the profiler session.
    coordinator.start()
    void video.play().catch(() => setPlaybackBlocked(true))

    return () => {
      coordinator.dispose()
      coordinatorRef.current = null
    }
  }, [engine, onMetrics, ready])

  // Forward preferences without recreating the coordinator.
  useEffect(() => {
    coordinatorRef.current?.setUpscaleMode(mode)
  }, [mode, ready])

  useEffect(() => {
    // "Source only" hides the canvas, so all upscaling work can stop.
    coordinatorRef.current?.setOutputVisible(view !== 'source')
  }, [view, ready])

  const togglePlayback = () => {
    const video = videoRef.current
    if (!video) return
    if (video.paused) {
      void video.play().then(() => setPlaybackBlocked(false))
    } else {
      video.pause()
    }
  }

  const showSource = view !== 'upscaled'
  const showOutput = view !== 'source'

  return (
    <section className="relative">
      <div className="mb-4 flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="mb-1 text-[10px] font-bold uppercase tracking-[0.24em] text-cyan-400">
            Comparison stage
          </p>
          <h2 className="text-xl font-semibold tracking-tight text-white">
            Source vs. reconstructed output
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Segmented label="Layout">
            <SegmentButton active={view === 'split'} onClick={() => setView('split')}>
              Split
            </SegmentButton>
            <SegmentButton active={view === 'source'} onClick={() => setView('source')}>
              480p source
            </SegmentButton>
            <SegmentButton active={view === 'upscaled'} onClick={() => setView('upscaled')}>
              AI output
            </SegmentButton>
          </Segmented>

          <Segmented label="Upscaler">
            <SegmentButton
              active={mode === 'bicubic'}
              disabled={!ready}
              onClick={() => setMode('bicubic')}
            >
              Bicubic
            </SegmentButton>
            <SegmentButton
              active={mode === 'neural'}
              disabled={!ready}
              onClick={() => setMode('neural')}
            >
              WebGPU AI
            </SegmentButton>
          </Segmented>

          <button
            type="button"
            disabled={!ready}
            onClick={togglePlayback}
            className="rounded-lg border border-white/10 bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:text-white disabled:opacity-40"
          >
            Play / pause
          </button>
        </div>
      </div>

      <div
        className={`grid overflow-hidden rounded-2xl border border-white/10 bg-slate-950 shadow-2xl shadow-black/30 ${
          view === 'split' ? 'lg:grid-cols-2' : ''
        }`}
      >
        {/* The <video> stays mounted in every layout: it is the frame source. */}
        <div className={showSource ? '' : 'pointer-events-none absolute h-px w-px overflow-hidden opacity-0'}>
          <MediaPanel label="Source" detail={`${INPUT_WIDTH} × ${INPUT_HEIGHT} · Native`}>
            <video
              ref={videoRef}
              className="aspect-video h-full w-full bg-black object-contain"
              src={src}
              muted
              loop
              playsInline
              controls
              preload="auto"
            />
          </MediaPanel>
        </div>

        <div
          className={`${showOutput ? '' : 'hidden'} ${
            view === 'split' ? 'border-t border-white/10 lg:border-l lg:border-t-0' : ''
          }`}
        >
          <MediaPanel
            label={outputLabel(mode, adaptive)}
            detail={`${OUTPUT_WIDTH} × ${OUTPUT_HEIGHT} · Canvas`}
            output
          >
            <canvas
              ref={canvasRef}
              className="aspect-video h-full w-full bg-black object-contain"
              width={OUTPUT_WIDTH}
              height={OUTPUT_HEIGHT}
            />
          </MediaPanel>
        </div>
      </div>

      {playbackBlocked && ready && (
        <button
          className="absolute left-1/2 top-1/2 z-30 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-400 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-xl shadow-cyan-950/40"
          type="button"
          onClick={togglePlayback}
        >
          Start playback
        </button>
      )}

      {notice && (
        <div className="mt-3 rounded-lg border border-amber-400/20 bg-amber-400/10 px-4 py-3 text-sm text-amber-200">
          {notice}
        </div>
      )}
    </section>
  )
}

function outputLabel(mode: UpscaleMode, adaptive: AdaptiveSnapshot): string {
  if (mode === 'bicubic') return 'Bicubic ×2'
  switch (adaptive.mode) {
    case 'full-neural':
      return 'FastSR ×2'
    case 'frame-skip':
      return 'FastSR ×2 · frame skipping'
    case 'canvas-fallback':
      return 'Canvas fallback ×2'
  }
}

interface SegmentedProps {
  label: string
  children: ReactNode
}

function Segmented({ label, children }: SegmentedProps) {
  return (
    <div
      role="group"
      aria-label={label}
      className="inline-flex rounded-lg border border-white/10 bg-slate-900 p-1"
    >
      {children}
    </div>
  )
}

interface SegmentButtonProps {
  active: boolean
  disabled?: boolean
  children: string
  onClick: () => void
}

function SegmentButton({ active, disabled = false, children, onClick }: SegmentButtonProps) {
  return (
    <button
      className={`rounded-md px-3 py-2 text-xs font-semibold transition ${
        active ? 'bg-white text-slate-950 shadow' : 'text-slate-400 hover:text-white'
      } disabled:cursor-not-allowed disabled:opacity-40`}
      type="button"
      aria-pressed={active}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  )
}

interface MediaPanelProps {
  label: string
  detail: string
  output?: boolean
  children: ReactNode
}

function MediaPanel({ label, detail, output = false, children }: MediaPanelProps) {
  return (
    <div>
      <div className="flex items-center justify-between border-b border-white/8 bg-slate-900/70 px-4 py-3">
        <span className="flex items-center gap-2 text-xs font-semibold text-slate-100">
          <span
            className={`h-1.5 w-1.5 rounded-full ${output ? 'bg-cyan-400' : 'bg-slate-500'}`}
          />
          {label}
        </span>
        <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
          {detail}
        </span>
      </div>
      <div className="relative aspect-video overflow-hidden bg-black">{children}</div>
    </div>
  )
}
