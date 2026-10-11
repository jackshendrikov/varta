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

/**
 * Частка процедур близької суми, вище за які стоїть процедура: ціла частина процентиля, вниз і з допуском
 * проти похибки float (0,29 → 29%). «Вище, ніж у 100%» неможливе, тож самий верх читається як «99% і більше».
 */
export function sharePlacedBelow(percentile: number): string {
  const share = Math.min(100, Math.max(0, Math.floor(percentile * 100 + 1e-9)))
  return share >= 100 ? '99% і більше' : `${share}%`
}
