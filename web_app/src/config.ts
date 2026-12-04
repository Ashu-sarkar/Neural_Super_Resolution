/**
 * Pure constants shared by the engine and the UI. No DOM, React or bundler
 * imports so every engine module stays portable (workers, MV3 content
 * scripts, Node-based tests).
 */

export const INPUT_WIDTH = 854
export const INPUT_HEIGHT = 480
export const UPSCALE_FACTOR = 2
export const OUTPUT_WIDTH = INPUT_WIDTH * UPSCALE_FACTOR
export const OUTPUT_HEIGHT = INPUT_HEIGHT * UPSCALE_FACTOR

export const INPUT_PLANE_SIZE = INPUT_WIDTH * INPUT_HEIGHT
export const OUTPUT_PLANE_SIZE = OUTPUT_WIDTH * OUTPUT_HEIGHT
export const INPUT_FLOAT_COUNT = INPUT_PLANE_SIZE * 3
export const OUTPUT_FLOAT_COUNT = OUTPUT_PLANE_SIZE * 3

/** NCHW tensor shape expected by `fsrcnn_x2_fp16.onnx`. */
export const INPUT_SHAPE = [1, 3, INPUT_HEIGHT, INPUT_WIDTH] as const

/** 60 FPS frame budget. */
export const TARGET_FRAME_MS = 1000 / 60

/** FP16 tensors on the GPU path: two halves packed per 32-bit word. */
export const INPUT_HALF_BYTES = INPUT_FLOAT_COUNT * 2
export const OUTPUT_HALF_BYTES = OUTPUT_FLOAT_COUNT * 2

/** Asset paths, relative to the app (or extension) root. */
/** FP32 in/out (FP16 inside): CPU-staged path and WASM fallback. */
export const MODEL_PATH = 'models/fsrcnn_x2_fp16.onnx'
/** FP16 in/out, no boundary casts: GPU-resident path (see make_fp16_io.py). */
export const MODEL_PATH_FP16_IO = 'models/fsrcnn_x2_fp16io.onnx'
export const ORT_WASM_DIR = 'ort/'
export const SAMPLE_VIDEO_PATH = 'sample_480p.mp4'
