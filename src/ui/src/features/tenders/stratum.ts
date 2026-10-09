import { AMOUNT_BAND_LABELS, SEGMENT_LABELS } from './codes'

const STRATUM_PATTERN = /^([^:]+):(.+)$/

/** Людський підпис групи схожих закупівель «сегмент:смуга суми»; для невідомого коду повертає null, а не здогадку. */
export function describeStratum(stratum: string | null | undefined): string | null {
  if (!stratum) return null
  const match = STRATUM_PATTERN.exec(stratum)
  const segment = match ? SEGMENT_LABELS[match[1] ?? ''] : undefined
  const band = match ? AMOUNT_BAND_LABELS[match[2] ?? ''] : undefined
  return segment && band ? `${segment}, ${band}` : null
}

/** Позиція 0..1 у ціле місце 0–100; вниз, щоб 0,999 не став 100-м, з допуском проти похибки float (0,29 → 29). */
export function percentileRank(percentile: number): number {
  return Math.min(100, Math.max(0, Math.floor(percentile * 100 + 1e-9)))
}
