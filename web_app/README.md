# web_app

Browser side of the project (see the [root README](../README.md) for the overview).

```bash
npm install
npm run dev     # http://localhost:5173
npm run lint    # oxlint
npm run build   # type-check and production build
```

## `src/`: demo app

A React UI over a React-free engine (`src/engine/`, exported from `engine/index.ts`):

| Module | Role |
|---|---|
| `PipelineCoordinator` | Per-frame loop outside React; at most one frame in flight |
| `AdaptiveController` | Picks neural, scale-only or cached output from measured latency |
| `ContentAnalyzer` | Detects static frames so they can be reused |
| `FrameCapture`, `GpuFrameProcessor`, `FrameBufferPool` | Keep frames GPU-resident in FP16 |
| `InferenceEngine` | ONNX Runtime Web (WebGPU) session |
| `BandwidthEstimator`, `BenchmarkProfiler` | Delivery-tier estimate and telemetry |

## `lab/`: WebGPU runner, profiling, extension

| File | Role |
|---|---|
| `sr-runner.js` | Dependency-free WebGPU runner; weights compiled into WGSL |
| `content-ui.js` | Extension UI: finds the video, overlays the upscaled canvas |
| `build.mjs` | Bundles runner + weights into `../extension/content.js` and `gpu-bench.html` |
| `index.html` | `?mode=verify \| speed \| sustain`: correctness vs PyTorch and timing |
| `profile.html` | Per-stage frame profiler and CPU↔GPU data-path tests |
| `quality.html`, `hw.html` | Quality comparison and hardware report |
| `extension-test.html` | Runs the built extension on a local page (copy `../extension/content.js` to `lab/content.test.js` first) |
| `data/models.json` | Weights of every exported model |

Rebuild the extension after exporting a model:

```bash
node lab/build.mjs rgb_d56_lecture
```
