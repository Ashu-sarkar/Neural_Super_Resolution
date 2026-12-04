import { INPUT_HEIGHT, INPUT_WIDTH } from '../config'

/**
 * Static / low-complexity scene detector.
 *
 * Each frame is reduced to a sparse luma grid (one sample every
 * `sampleStride` pixels, ~6k samples at the default stride) and compared with
 * the *reference* frame: the last frame that actually went through the neural
 * model. Comparing against the reference rather than the previous frame is
 * what makes slow changes (fades, handwriting appearing on a slide) safe:
 * their per-frame delta is tiny, but it accumulates against the reference
 * until it crosses the threshold and triggers a fresh inference.
 *
 * A frame is "static" when ALL of these hold:
 *   - mean absolute luma delta        < maxMeanDiff      (global change)
 *   - fraction of samples that moved  < maxChangedRatio  (area of change)
 *   - worst tile's mean delta         < maxTileMeanDiff  (localised change,
 *                                                         e.g. a cursor or pen)
 *   - the reference is younger than maxBypassMs          (bounded staleness)
 *
 * Everything lives in preallocated typed arrays; `analyze` allocates nothing.
 */

export interface ContentAnalyzerOptions {
  /** Pixels between luma samples, both axes. */
  sampleStride: number
  tileCols: number
  tileRows: number
  /** A sample counts as "changed" when its luma delta exceeds this (0-255). */
  pixelDelta: number
  maxMeanDiff: number
  maxChangedRatio: number
  maxTileMeanDiff: number
  /** Force a refresh inference at least this often, even on a static scene. */
  maxBypassMs: number
}

export const DEFAULT_ANALYZER_OPTIONS: ContentAnalyzerOptions = {
  sampleStride: 8,
  tileCols: 8,
  tileRows: 6,
  pixelDelta: 10,
  maxMeanDiff: 0.6,
  maxChangedRatio: 0.004,
  maxTileMeanDiff: 3,
  maxBypassMs: 4000,
}

/** Mutable stats object reused every frame (read it, don't retain it). */
export interface ContentStats {
  meanDiff: number
  changedRatio: number
  maxTileDiff: number
  /** FNV-1a hash of the 5-bit-quantised luma grid; equal => visually identical. */
  checksum: number
  identical: boolean
  isStatic: boolean
}

/** Sample layout, shared with the GPU sampler so both paths see identical points. */
export interface LumaGrid {
  readonly stride: number
  readonly cols: number
  readonly rows: number
}

const FNV_OFFSET = 0x811c9dc5 | 0
const FNV_PRIME = 0x01000193

export class ContentAnalyzer {
  public readonly stats: ContentStats = {
    meanDiff: 0,
    changedRatio: 0,
    maxTileDiff: 0,
    checksum: 0,
    identical: false,
    isStatic: false,
  }

  private readonly options: ContentAnalyzerOptions
  private readonly clock: () => number
  private readonly sampleCount: number
  public readonly grid: LumaGrid
  private readonly offsets: Uint32Array // RGBA byte offset of each sample
  private readonly tileOf: Uint8Array // tile index of each sample
  private readonly tileSamples: Uint32Array
  private readonly tileDiff: Uint32Array

  // Double-buffered luma grids: swapped (not copied) when committing.
  private current: Uint8Array
  private reference: Uint8Array
  private referenceChecksum = 0
  private referenceAt = 0
  private hasReference = false

  public constructor(
    options: Partial<ContentAnalyzerOptions> = {},
    clock: () => number = () => performance.now(),
  ) {
    this.options = { ...DEFAULT_ANALYZER_OPTIONS, ...options }
    this.clock = clock

    const { sampleStride: stride, tileCols, tileRows } = this.options
    const cols = Math.floor(INPUT_WIDTH / stride)
    const rows = Math.floor(INPUT_HEIGHT / stride)
    this.sampleCount = cols * rows
    this.grid = { stride, cols, rows }
    this.offsets = new Uint32Array(this.sampleCount)
    this.tileOf = new Uint8Array(this.sampleCount)
    this.tileSamples = new Uint32Array(tileCols * tileRows)
    this.tileDiff = new Uint32Array(tileCols * tileRows)
    this.current = new Uint8Array(this.sampleCount)
    this.reference = new Uint8Array(this.sampleCount)

    // Centre samples within their stride cell; precompute offsets and tiles
    // once so the per-frame loop is pure arithmetic.
    for (let row = 0, index = 0; row < rows; row += 1) {
      const y = row * stride + (stride >> 1)
      const tileRow = Math.floor((row * tileRows) / rows)
      for (let col = 0; col < cols; col += 1, index += 1) {
        const x = col * stride + (stride >> 1)
        this.offsets[index] = (y * INPUT_WIDTH + x) * 4
        const tile = tileRow * tileCols + Math.floor((col * tileCols) / cols)
        this.tileOf[index] = tile
        this.tileSamples[tile] += 1
      }
    }
  }

  /** True if the most recent `analyze` call judged the frame static. */
  public get lastWasStatic(): boolean {
    return this.stats.isStatic
  }

  /**
   * Compares an RGBA frame (INPUT_WIDTH x INPUT_HEIGHT) with the reference.
   * Returns true when inference can be bypassed and the cached upscaled
   * frame reused. Does NOT advance the reference; call `commitReference`
   * once the frame is actually sent to the model.
   */
  public analyze(rgba: Uint8ClampedArray): boolean {
    const { offsets, current } = this
    for (let i = 0; i < this.sampleCount; i += 1) {
      const o = offsets[i]
      // Integer BT.601-ish luma: (77R + 150G + 29B) / 256
      current[i] = (77 * rgba[o] + 150 * rgba[o + 1] + 29 * rgba[o + 2]) >> 8
    }
    return this.compareCurrent()
  }

  /**
   * Same as `analyze`, for a luma grid already sampled elsewhere (the GPU
   * path's `sample_luma` shader), laid out as `grid` describes.
   */
  public analyzeLuma(luma: ArrayLike<number>): boolean {
    if (luma.length < this.sampleCount) {
      throw new Error(`Luma grid has ${luma.length} samples; expected ${this.sampleCount}.`)
    }
    const current = this.current
    for (let i = 0; i < this.sampleCount; i += 1) {
      current[i] = luma[i]
    }
    return this.compareCurrent()
  }

  private compareCurrent(): boolean {
    const { tileOf, current, reference, tileDiff, tileSamples } = this
    const pixelDelta = this.options.pixelDelta
    const compare = this.hasReference
    const count = this.sampleCount

    tileDiff.fill(0)
    let checksum = FNV_OFFSET
    let diffSum = 0
    let changed = 0

    for (let i = 0; i < count; i += 1) {
      const luma = current[i]
      checksum = Math.imul(checksum ^ (luma >> 3), FNV_PRIME)

      if (compare) {
        const delta = luma > reference[i] ? luma - reference[i] : reference[i] - luma
        diffSum += delta
        tileDiff[tileOf[i]] += delta
        if (delta > pixelDelta) changed += 1
      }
    }

    const stats = this.stats
    stats.checksum = checksum >>> 0
    stats.identical = compare && checksum === this.referenceChecksum
    stats.meanDiff = compare ? diffSum / count : 0
    stats.changedRatio = compare ? changed / count : 1

    let maxTile = 0
    if (compare) {
      for (let t = 0; t < tileDiff.length; t += 1) {
        const mean = tileSamples[t] === 0 ? 0 : tileDiff[t] / tileSamples[t]
        if (mean > maxTile) maxTile = mean
      }
    }
    stats.maxTileDiff = maxTile

    const fresh = this.clock() - this.referenceAt < this.options.maxBypassMs
    const o = this.options
    stats.isStatic =
      compare &&
      fresh &&
      (stats.identical ||
        (stats.meanDiff < o.maxMeanDiff &&
          stats.changedRatio < o.maxChangedRatio &&
          maxTile < o.maxTileMeanDiff))

    return stats.isStatic
  }

  /** The analysed frame is being upscaled: it becomes the new reference. */
  public commitReference(): void {
    const swap = this.reference
    this.reference = this.current
    this.current = swap
    this.referenceChecksum = this.stats.checksum | 0
    this.referenceAt = this.clock()
    this.hasReference = true
    this.stats.isStatic = false
  }

  /** The cached upscaled frame can no longer be trusted (error, mode switch). */
  public invalidate(): void {
    this.hasReference = false
    this.stats.isStatic = false
  }
}
