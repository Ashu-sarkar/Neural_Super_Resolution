# Laptop super-resolution: experiment report (2026-11-28)

## Verdict
- **Can it be optimised further? Yes.** A hand-written WebGPU runner is 3.3-7x faster than ONNX Runtime Web on the same designs, on the one machine tested.
- **Can it be an extension? Likely yes, for desktop Chrome/Edge.** A prototype works when injected into a local test page. It has **not** been installed as an extension or tried on any real website.
- **Is "any decent laptop" proven? No.** Everything was measured on one Apple M4 MacBook Air (10-core GPU).

## Quality on unseen video (PSNR dB / SSIM, 12 frames each, higher is better)
Scored in PyTorch / ONNX Runtime (CPU), not read back from the browser. The browser runner matches PyTorch within 1 level of 255 away from the frame edges.

| Method | Multiply-adds per pixel | Waterfall | Animation | Your clip, clean | Your clip, H.264 480p |
|---|---|---|---|---|---|
| bicubic | 0 | 28.69 / .866 | 31.07 / .887 | 25.42 / .824 | 25.05 / .801 |
| bicubic + sharpen | 0 | 29.18 / .887 | 31.48 / .902 | 25.95 / .850 | 25.46 / .823 |
| current shipped (30k iters) | 10056 | 29.94 / .906 | 32.47 / .917 | 26.87 / .882 | 26.22 / .851 |
| rgb_d56 | 10056 | 29.92 / .905 | 32.44 / .916 | 26.86 / .882 | 26.21 / .851 |
| rgb_d32 | 7968 | 29.88 / .905 | 32.40 / .915 | 26.78 / .878 | 26.15 / .849 |
| rgb_d16 | 3344 | 29.81 / .903 | 32.25 / .913 | 26.59 / .871 | 25.99 / .842 |
| rgb_big | 16040 | 29.95 / .906 | 32.53 / .918 | 26.99 / .885 | 26.32 / .854 |
| rgb_big_rep | 16040 | 29.93 / .906 | 32.48 / .917 | 26.89 / .881 | 26.23 / .851 |
| y_d32 | 5504 | 29.87 / .906 | 32.17 / .917 | 26.84 / .881 | 26.22 / .851 |
| y_d16 | 1968 | 29.77 / .904 | 32.02 / .915 | 26.64 / .874 | 26.05 / .845 |
| y_c8 | 1512 | 29.81 / .904 | 32.05 / .915 | 26.71 / .877 | 26.11 / .847 |
| y_c8_rep | 1512 | 29.80 / .904 | 32.08 / .916 | 26.69 / .877 | 26.09 / .847 |

`rgb_*` work on colour, `y_*` on brightness only. New variants: 20k iterations on the same 100 training frames. Visual crops: `laptop_comparison.png`.

- `y_c8` uses 6.6x less maths than `rgb_d56` and is 0.10-0.39 dB behind it.
- The bigger design gains only 0.03-0.13 dB over `rgb_d56`. The small training set may be the limit (not tested).
- Multi-branch ("rep") training gave no gain here.
- Plain sharpening gets roughly 30-40% of the neural PSNR gain.

## Speed on the M4, ms per 854x480 frame
Back-to-back frames, median of 3 alternating rounds. The custom figure includes input preparation and drawing; the ONNX Runtime figure is the model only.

| Design | Custom runner p50 | ONNX Runtime p50 |
|---|---|---|
| rgb_big | 8.3 | 28.2 |
| rgb_big_rep | 8.6 | 28.6 |
| rgb_d56 | 5.8 | 22.6 |
| rgb_d32 | 4.3 | 18.2 |
| y_d32 | 3.1 | 16.1 |
| rgb_d16 | 2.2 | 13.0 |
| y_d16 | 1.6 | 10.3 |
| y_c8 | 1.2 | 8.9 |
| y_c8_rep | 1.2 | 9.2 (2 rounds) |

- **Real video, `rgb_d56`, extension script:** 29.8 of 30 fps upscaled, 13 ms median, 19 ms p95. Higher than the back-to-back figure; a likely reason is the GPU clocking down between frames (not verified).
- **3-minute non-stop run, `rgb_d56`:** 4.6 ms in the first window, 6.3 ms in the last (p95 6.5 ms).
- **Shader compile on first load:** 0.2-0.55 s.
- **Download:** extension script 106 KB (41 KB gzipped) against a ~29 MB ONNX Runtime WASM file.

## Other laptops (estimate only)
Public peak figures: M4 about 4.3 TFLOPS; Intel Iris Xe (80 EU) 1.1-1.9; RTX 4050 Laptop 8-12. Scaling by these puts `rgb_d56` on Iris Xe anywhere from about 13 ms (back-to-back basis) to 50 ms (real-video basis), so it may or may not hold 30 fps. Peak figures are a poor predictor. Run `web_app/lab/gpu-bench.html` on the actual machine.

## Recommendation
1. Use the custom runner.
2. Default `rgb_d56` (same quality as today); fall back to `y_c8`, then to sharpening or no processing.
3. Drop the bigger designs.
4. Next gains: more varied training data with compression damage; pick the tier automatically; skip unchanged frames; try `shader-f16` where present.

## Extension prototype: limits
Load with `chrome://extensions` -> Developer mode -> Load unpacked -> the `extension/` folder.

- Not tried as an installed extension, so WebGPU access and site security rules are unverified.
- The overlay will not show in fullscreen as written (it is attached to the page body).
- DRM-protected video, and cross-origin video without permission headers, cannot be read.
- Sources above 960x540 are skipped.
- Overlay covers captions or controls drawn over the video.
- Runs on all sites; narrow this before sharing it.

## Reproduce
- Train: `python mobile/train_variants.py <names>` (from `model_pipeline/`)
- Score and export: `python mobile/evaluate_export.py <dir containing deskclip/hr_1708.mkv>`
- Check and time in the browser: `/lab/index.html?mode=verify|speed|sustain`
- Build benchmark and extension: `node lab/build.mjs rgb_d56` (from `web_app/`)

## Sources for the GPU figures
- https://www.cpu-monkey.com/en/igpu-apple_m4_10_core
- https://nanoreview.net/en/gpu-list/integrated-graphics-rating
- https://nanoreview.net/en/gpu-list/laptop-graphics-rating
