const STRATUM_PATTERN = /^([^:]+):(\d+)k_(\d+)k$/

/** Читабельний підпис страти за кодом «сегмент:межа_межа»; невідомий формат повертається як є. */
export function describeStratum(stratum: string | null | undefined): string | null {
  if (!stratum) return null
  const match = STRATUM_PATTERN.exec(stratum)
  if (!match) return `страта ${stratum}`
  const [, segment, from, to] = match
  return `сегмент ${segment} · ${from}–${to} тис. грн`
}

/** Процентиль 0..1 у ціле місце 0–100; вниз, щоб 0,999 не став 100-м, з допуском проти похибки float (0,29 → 29). */
export function percentileRank(percentile: number): number {
  return Math.min(100, Math.max(0, Math.floor(percentile * 100 + 1e-9)))
}
