/**
 * Estimates the delivery bandwidth saved by streaming a low-resolution
 * rendition and reconstructing the higher tier on-device.
 *
 * Bitrates are typical H.264 ABR-ladder midpoints, NOT measurements of the
 * sample clip. They are explicit constants so a production build can swap in
 * the real ladder from the manifest (HLS/DASH) or the measured segment sizes.
 */

export interface DeliveryTier {
  readonly label: string
  readonly kbps: number
}

export const DELIVERY_TIERS = {
  '480p': { label: '480p', kbps: 1750 },
  '720p': { label: '720p', kbps: 3000 },
  '1080p': { label: '1080p', kbps: 5000 },
} as const satisfies Record<string, DeliveryTier>

export interface BandwidthSnapshot {
  readonly streamedLabel: string
  readonly renderedLabel: string
  readonly streamedMbps: number
  readonly equivalentMbps: number
  /** 0-100: reduction vs. streaming the rendered tier natively. */
  readonly savingsPercent: number
  /** Cumulative data not downloaded this session, in megabytes. */
  readonly savedMegabytes: number
  readonly playedSeconds: number
}

export const INITIAL_BANDWIDTH: BandwidthSnapshot = {
  streamedLabel: DELIVERY_TIERS['480p'].label,
  renderedLabel: DELIVERY_TIERS['1080p'].label,
  streamedMbps: DELIVERY_TIERS['480p'].kbps / 1000,
  equivalentMbps: DELIVERY_TIERS['1080p'].kbps / 1000,
  savingsPercent: Math.round((1 - 1750 / 5000) * 100),
  savedMegabytes: 0,
  playedSeconds: 0,
}

export class BandwidthEstimator {
  private readonly streamed: DeliveryTier
  private readonly equivalent: DeliveryTier
  private playedSeconds = 0

  public constructor(
    streamed: DeliveryTier = DELIVERY_TIERS['480p'],
    equivalent: DeliveryTier = DELIVERY_TIERS['1080p'],
  ) {
    this.streamed = streamed
    this.equivalent = equivalent
  }

  /** Accumulate wall-clock seconds of actual playback. */
  public addPlayback(seconds: number): void {
    this.playedSeconds += seconds
  }

  public snapshot(): BandwidthSnapshot {
    const savedKbps = this.equivalent.kbps - this.streamed.kbps
    return {
      streamedLabel: this.streamed.label,
      renderedLabel: this.equivalent.label,
      streamedMbps: this.streamed.kbps / 1000,
      equivalentMbps: this.equivalent.kbps / 1000,
      savingsPercent: Math.round((savedKbps / this.equivalent.kbps) * 100),
      savedMegabytes: (savedKbps * this.playedSeconds) / 8 / 1000,
      playedSeconds: this.playedSeconds,
    }
  }
}
