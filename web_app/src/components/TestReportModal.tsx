import {
  TARGET_INFERENCE_LATENCY_MS,
  TARGET_SUSTAINED_FPS,
  type BenchmarkTestReport,
} from '../engine/BenchmarkProfiler'

interface TestReportModalProps {
  report: BenchmarkTestReport
  onClose: () => void
}

const REPORT_FILENAME = 'superres_benchmark_report.json'

export function TestReportModal({ report, onClose }: TestReportModalProps) {
  const { summary, activeBackend } = report
  const latencyOk = summary.inferenceLatency.avg > 0 && summary.inferenceLatency.avg < TARGET_INFERENCE_LATENCY_MS
  const fpsOk = summary.averageFPS >= TARGET_SUSTAINED_FPS * 0.9
  const bypassPercent = summary.bypassRate * 100

  const heapLabel = !report.heapProfilingSupported
    ? 'Unavailable'
    : summary.heapStable
      ? 'Zero-GC verified'
      : `${summary.gcSpikes} GC-attributed spike${summary.gcSpikes === 1 ? '' : 's'}`

  const heapTone = !report.heapProfilingSupported
    ? 'neutral'
    : summary.heapStable
      ? 'good'
      : 'warn'

  return (
    <div
      className="fixed inset-0 z-50 grid place-items-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="presentation"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-labelledby="benchmark-report-title"
        aria-modal="true"
        className="w-full max-w-2xl overflow-hidden rounded-2xl border border-white/10 bg-[#0b1018] shadow-2xl shadow-black/50"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="flex items-start justify-between gap-4 border-b border-white/8 px-5 py-4">
          <div>
            <p className="mb-1 text-[10px] font-bold uppercase tracking-[0.24em] text-cyan-400">
              Session diagnostics
            </p>
            <h2 id="benchmark-report-title" className="text-lg font-semibold text-white">
              Benchmark report
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              {activeBackend} · {(report.sessionDurationMs / 1000).toFixed(1)} s ·{' '}
              {summary.presentedFrames.toLocaleString()} frames
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-white/10 px-2.5 py-1 text-xs text-slate-400 hover:text-white"
          >
            Close
          </button>
        </header>

        <div className="grid gap-3 p-5 sm:grid-cols-2">
          <SummaryCard
            label="Average latency"
            value={`${summary.inferenceLatency.avg.toFixed(2)} ms`}
            detail={`Target < ${TARGET_INFERENCE_LATENCY_MS} ms on WebGPU / M4 · p95 ${summary.inferenceLatency.p95.toFixed(1)} · p99 ${summary.inferenceLatency.p99.toFixed(1)}`}
            tone={summary.inferenceLatency.samples === 0 ? 'neutral' : latencyOk ? 'good' : 'warn'}
          />
          <SummaryCard
            label="Sustained FPS"
            value={summary.averageFPS.toFixed(0)}
            detail={`Target ${TARGET_SUSTAINED_FPS} FPS · session average ${summary.averageFPS.toFixed(1)} · last 1 s ${summary.sustainedFPS.toFixed(0)}`}
            tone={summary.presentedFrames === 0 ? 'neutral' : fpsOk ? 'good' : 'warn'}
          />
          <SummaryCard
            label="Bypass efficiency"
            value={`${bypassPercent.toFixed(0)}%`}
            detail={`${bypassPercent.toFixed(0)}% of frames bypassed due to static content (${summary.bypassedFrames.toLocaleString()} / ${summary.presentedFrames.toLocaleString()})`}
            tone="accent"
          />
          <SummaryCard
            label="Heap stability"
            value={heapLabel}
            detail={
              report.heapProfilingSupported
                ? `JS heap avg ${summary.heapUsageMB.avg.toFixed(1)} MB · spikes counted when frame > 25 ms with ≥ 2 MB heap shift`
                : 'performance.memory is Chrome-only; heap telemetry is skipped on this browser'
            }
            tone={heapTone}
          />
        </div>

        <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-white/8 px-5 py-4">
          <p className="text-[11px] text-slate-500">
            Raw timestamped samples are included in the JSON payload for regression tracking.
          </p>
          <button
            type="button"
            onClick={() => downloadReport(report)}
            className="rounded-lg bg-cyan-400 px-3 py-2 text-xs font-semibold text-slate-950 shadow shadow-cyan-950/30"
          >
            Download JSON Report
          </button>
        </footer>
      </div>
    </div>
  )
}

function downloadReport(report: BenchmarkTestReport): void {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = REPORT_FILENAME
  link.click()
  URL.revokeObjectURL(url)
}

interface SummaryCardProps {
  label: string
  value: string
  detail: string
  tone: 'neutral' | 'good' | 'warn' | 'accent'
}

function SummaryCard({ label, value, detail, tone }: SummaryCardProps) {
  const valueColor =
    tone === 'good'
      ? 'text-emerald-300'
      : tone === 'warn'
        ? 'text-amber-300'
        : tone === 'accent'
          ? 'text-cyan-300'
          : 'text-slate-100'

  return (
    <article className="rounded-xl border border-white/10 bg-slate-950/80 p-4">
      <p className="mb-1 text-[10px] font-bold uppercase tracking-[0.2em] text-slate-500">{label}</p>
      <p className={`font-mono text-xl font-semibold tabular-nums ${valueColor}`}>{value}</p>
      <p className="mt-2 text-[11px] leading-5 text-slate-500">{detail}</p>
    </article>
  )
}
