import { useState, type ReactNode } from 'react'

import { OUTPUT_HEIGHT, OUTPUT_WIDTH, TARGET_FRAME_MS } from '../config'
import { DEFAULT_ADAPTIVE_OPTIONS } from '../engine/AdaptiveController'
import type { PerformanceMode } from '../engine/AdaptiveController'
import { BenchmarkProfiler, type BenchmarkTestReport } from '../engine/BenchmarkProfiler'
import type { FrameMetrics } from '../types'
import { TestReportModal } from './TestReportModal'

interface MetricsPanelProps {
  metrics: FrameMetrics
}

const { degradeAboveMs, recoverBelowMs } = DEFAULT_ADAPTIVE_OPTIONS
const GAUGE_MAX_MS = 40

const MODE_STYLE: Record<PerformanceMode, { dot: string; text: string }> = {
  'full-neural': { dot: 'bg-emerald-400 shadow-[0_0_8px_#34d399]', text: 'text-emerald-300' },
  'frame-skip': { dot: 'bg-amber-300 shadow-[0_0_8px_#fcd34d]', text: 'text-amber-200' },
  'canvas-fallback': { dot: 'bg-red-400 shadow-[0_0_8px_#f87171]', text: 'text-red-300' },
}

export function MetricsPanel({ metrics }: MetricsPanelProps) {
  const { adaptive, content, bandwidth } = metrics
  const withinBudget = metrics.frameTimeMs > 0 && metrics.frameTimeMs < TARGET_FRAME_MS
  const style = MODE_STYLE[adaptive.mode]
  const [report, setReport] = useState<BenchmarkTestReport | null>(null)

  return (
    <div className="mt-6 grid gap-4 lg:grid-cols-3">
      <DataSaverBanner metrics={metrics} />

      {/* Adaptive performance mode */}
      <Card title="Performance mode" className="lg:col-span-1">
        <div className="mb-3 flex items-center gap-2">
          <span className={`h-2 w-2 rounded-full ${style.dot}`} />
          <span className={`text-sm font-semibold ${style.text}`}>{adaptive.label}</span>
          {adaptive.probing && (
            <span className="rounded bg-white/10 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-slate-300">
              Probing GPU
            </span>
          )}
        </div>
        <p className="mb-4 text-xs text-slate-400">{adaptive.description}</p>

        <LatencyGauge rolling={adaptive.rollingLatencyMs} samples={adaptive.samples} />

        <p className="mt-4 text-[11px] leading-5 text-slate-500">
          {adaptive.lastReason}
          {adaptive.nextProbeInMs !== null &&
            ` · next GPU probe in ${(adaptive.nextProbeInMs / 1000).toFixed(1)} s`}
        </p>
      </Card>

      {/* Content-aware bypass */}
      <Card title="Content-aware bypass" className="lg:col-span-1">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
          <Metric
            label="Inference skipped"
            value={`${(content.bypassRatio * 100).toFixed(0)} %`}
            accent
          />
          <Metric label="Neural duty (1 s)" value={`${content.neuralDutyPercent.toFixed(0)} %`} />
          <Metric label="Frames upscaled" value={content.inferredFrames.toLocaleString()} />
          <Metric label="Frames bypassed" value={content.bypassedFrames.toLocaleString()} />
          <Metric label="Frames scaled" value={content.scaledFrames.toLocaleString()} />
          <Metric label="Frames dropped" value={content.droppedFrames.toLocaleString()} />
          <Metric label="Mean frame Δ" value={content.meanDiff.toFixed(2)} />
          <Metric label="Scene" value={content.bypassRatio > 0.5 ? 'Mostly static' : 'Dynamic'} />
        </dl>
      </Card>

      {/* Runtime telemetry */}
      <Card title="Live telemetry" className="lg:col-span-1">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
          <Metric
            label="Backend"
            value={metrics.backend === 'webgpu' ? 'WebGPU' : 'WASM fallback'}
            accent
          />
          <Metric
            label="Playback"
            value={`${metrics.fps < 10 ? metrics.fps.toFixed(1) : metrics.fps.toFixed(0)} FPS`}
          />
          <Metric label="Inference" value={`${metrics.inferenceLatencyMs.toFixed(1)} ms`} />
          <Metric
            label="Frame time"
            value={`${metrics.frameTimeMs.toFixed(1)} ms`}
            tone={metrics.frameTimeMs === 0 ? 'neutral' : withinBudget ? 'good' : 'warn'}
          />
          <Metric label="Frame pool" value={`${metrics.pooledMemoryMb.toFixed(1)} MB`} />
          <Metric
            label="Capture path"
            value={
              metrics.gpuResident
                ? 'GPU-resident (FP16)'
                : metrics.zeroCopyCapture
                  ? 'VideoFrame (0-copy)'
                  : 'Canvas readback'
            }
          />
        </dl>
        <p className="mt-4 text-[11px] text-slate-500">
          60 FPS budget: &lt; {(Math.floor(TARGET_FRAME_MS * 10) / 10).toFixed(1)} ms per frame · session{' '}
          {bandwidth.playedSeconds.toFixed(0)} s
        </p>
        <button
          type="button"
          onClick={() => setReport(BenchmarkProfiler.instance.exportTestReport())}
          className="mt-4 w-full rounded-lg border border-cyan-400/30 bg-cyan-400/10 px-3 py-2 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-400/15"
        >
          Export Benchmark Report
        </button>
      </Card>

      {report && <TestReportModal report={report} onClose={() => setReport(null)} />}
    </div>
  )
}

function DataSaverBanner({ metrics }: { metrics: FrameMetrics }) {
  const { bandwidth, adaptive, backend } = metrics

  const renderer =
    adaptive.mode === 'canvas-fallback'
      ? 'canvas scaling (GPU recovering)'
      : backend === 'webgpu'
        ? 'WebGPU'
        : 'WASM'

  return (
    <section className="lg:col-span-3 overflow-hidden rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06]">
      <div className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
        <div className="max-w-3xl">
          <p className="mb-1 text-[10px] font-bold uppercase tracking-[0.22em] text-emerald-300">
            Data saver
          </p>
          <p className="text-sm leading-6 text-slate-100 sm:text-base">
            Streaming{' '}
            <strong className="text-white">{bandwidth.streamedLabel}</strong> equivalent data
            footprint{' '}
            <strong className="text-emerald-300">(-{bandwidth.savingsPercent}% bandwidth)</strong>{' '}
            while rendering{' '}
            <strong className="text-white">
              {OUTPUT_WIDTH}×{OUTPUT_HEIGHT} ({bandwidth.renderedLabel}-class)
            </strong>{' '}
            visual fidelity via {renderer}.
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Estimate vs. streaming {bandwidth.renderedLabel} natively (
            {bandwidth.streamedMbps.toFixed(2)} vs. {bandwidth.equivalentMbps.toFixed(2)} Mbps,
            typical H.264 ladder bitrates, not measured from this clip).
          </p>
        </div>

        <div className="shrink-0 text-right">
          <p className="font-mono text-3xl font-semibold tabular-nums text-emerald-300">
            {bandwidth.savedMegabytes.toFixed(1)}
            <span className="ml-1 text-sm text-emerald-400/70">MB</span>
          </p>
          <p className="text-[10px] uppercase tracking-wider text-slate-500">
            not downloaded this session
          </p>
        </div>
      </div>
    </section>
  )
}

function LatencyGauge({ rolling, samples }: { rolling: number; samples: number }) {
  const percent = (ms: number) => `${Math.min(100, (ms / GAUGE_MAX_MS) * 100)}%`
  const tone =
    rolling === 0
      ? 'bg-slate-600'
      : rolling < recoverBelowMs
        ? 'bg-emerald-400'
        : rolling <= degradeAboveMs
          ? 'bg-amber-300'
          : 'bg-red-400'

  return (
    <div>
      <div className="mb-2 flex justify-between text-[10px] font-semibold uppercase tracking-wider">
        <span className="text-slate-500">Rolling latency (1 s)</span>
        <span className="font-mono text-slate-200">
          {rolling.toFixed(1)} ms · {samples} samples
        </span>
      </div>
      <div className="relative h-1.5 rounded-full bg-white/8">
        <div
          className={`h-full rounded-full transition-[width] duration-300 ${tone}`}
          style={{ width: percent(rolling) }}
        />
        <Tick left={percent(recoverBelowMs)} />
        <Tick left={percent(degradeAboveMs)} />
      </div>
      <div className="relative mt-1 h-3 font-mono text-[9px] text-slate-500">
        <span className="absolute -translate-x-1/2" style={{ left: percent(recoverBelowMs) }}>
          {recoverBelowMs}
        </span>
        <span className="absolute -translate-x-1/2" style={{ left: percent(degradeAboveMs) }}>
          {degradeAboveMs} ms
        </span>
      </div>
    </div>
  )
}

function Tick({ left }: { left: string }) {
  return (
    <span
      className="absolute -top-0.5 h-2.5 w-px bg-white/40"
      style={{ left }}
      aria-hidden="true"
    />
  )
}

interface CardProps {
  title: string
  className?: string
  children: ReactNode
}

function Card({ title, className = '', children }: CardProps) {
  return (
    <section className={`rounded-xl border border-white/10 bg-slate-950/70 ${className}`}>
      <h3 className="border-b border-white/8 px-4 py-3 text-[10px] font-bold uppercase tracking-[0.22em] text-slate-400">
        {title}
      </h3>
      <div className="p-4">{children}</div>
    </section>
  )
}

interface MetricProps {
  label: string
  value: string
  accent?: boolean
  tone?: 'neutral' | 'good' | 'warn'
}

function Metric({ label, value, accent = false, tone = 'neutral' }: MetricProps) {
  const color = accent
    ? 'text-cyan-300'
    : tone === 'good'
      ? 'text-emerald-300'
      : tone === 'warn'
        ? 'text-amber-300'
        : 'text-slate-100'
  return (
    <div>
      <dt className="mb-0.5 text-[10px] uppercase tracking-wider text-slate-500">{label}</dt>
      <dd className={`font-mono text-xs ${color}`}>{value}</dd>
    </div>
  )
}
