/**
 * Public surface of the React-free engine. A Manifest V3 content script or
 * offscreen document can import from here without pulling in any UI code.
 */
export { AdaptiveController } from './AdaptiveController'
export type {
  AdaptiveOptions,
  AdaptiveSnapshot,
  FramePlan,
  PerformanceMode,
} from './AdaptiveController'
export { BandwidthEstimator, DELIVERY_TIERS } from './BandwidthEstimator'
export type { BandwidthSnapshot, DeliveryTier } from './BandwidthEstimator'
export { BenchmarkProfiler } from './BenchmarkProfiler'
export type {
  ActiveBackendLabel,
  BenchmarkTestReport,
  MetricSummary,
  TelemetrySample,
} from './BenchmarkProfiler'
export { ContentAnalyzer } from './ContentAnalyzer'
export type { ContentAnalyzerOptions, ContentStats } from './ContentAnalyzer'
export { FrameBufferPool } from './FrameBufferPool'
export type { FrameSlot, TensorFactory } from './FrameBufferPool'
export { InferenceEngine } from './InferenceEngine'
export { PipelineCoordinator } from './PipelineCoordinator'
export type { PipelineDeps } from './PipelineCoordinator'
