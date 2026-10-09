import type { components } from '@/lib/api/schema'
import type { StatsComparison } from './use-stats'
import { DISCLOSURE_LABELS } from '@/features/tenders/labels'

type MonthlyPoint = components['schemas']['MonthlyPoint']
type StatsGroup = components['schemas']['StatsGroup']
type Money = components['schemas']['Money']
type Coverage = components['schemas']['Coverage']

export const DISCLOSURES = ['mandatory', 'voluntary', 'deferred'] as const
const MONTHS_PER_YEAR = 12
const FIRST_MONTH = 1
const MONTH_DIGITS = 2
const SHORT_YEAR_DIGITS = 2

export function disclosureName(code: string): string {
  return DISCLOSURE_LABELS[code as keyof typeof DISCLOSURE_LABELS] ?? code
}

/** Місяць із ключа API (YYYY-MM або повна дата); невідомий формат не вгадується. */
export function monthKey(raw: string): string | null {
  const match = /^(\d{4})-(0[1-9]|1[0-2])(?:$|-\d{2}$)/.exec(raw)
  return match ? `${match[1]}-${match[2]}` : null
}

/** Усі місяці опублікованого періоду включно; пропущені місяці потім стають null, а не нулями. */
export function monthRange(from: string, to: string): string[] {
  const start = monthKey(from)
  const end = monthKey(to)
  if (!start || !end || start > end) return []
  const months: string[] = []
  const [startYear, startMonth] = start.split('-').map(Number) as [number, number]
  const [lastYear, lastMonth] = end.split('-').map(Number) as [number, number]
  let year = startYear
  let month = startMonth
  while (year < lastYear || (year === lastYear && month <= lastMonth)) {
    months.push(`${year}-${String(month).padStart(MONTH_DIGITS, '0')}`)
    month += 1
    if (month > MONTHS_PER_YEAR) {
      month = FIRST_MONTH
      year += 1
    }
  }
  return months
}

/** Партиції розкриття, які показуються: у порівнянному режимі лише обов'язкове. */
export function partitionsFor(points: MonthlyPoint[], comparison: StatsComparison): string[] {
  if (comparison === 'comparable') return ['mandatory']
  const extra = [...new Set(points.map((point) => point.disclosure))].filter(
    (item) => !(DISCLOSURES as readonly string[]).includes(item),
  )
  return [...DISCLOSURES, ...extra.sort()]
}

// pending: сторінку з цим місяцем ще не завантажено; missing: перелік повний, а запису немає.
export type MonthlyCellState = 'observed' | 'censored' | 'unobserved' | 'missing' | 'pending'
export type MonthlyTableRow = {
  month: string
  disclosure: string
  state: MonthlyCellState
  count: number | null
  amount: Money | null
  reason: string | null
  coverage: Coverage | null
}

/**
 * Рядки таблиці: кожен місяць періоду × кожна партиція. Відсутній запис позначено `missing`, цензурований -
 * `censored`; жоден із них не перетворюється на нуль.
 */
export function monthlyTableRows(
  points: MonthlyPoint[],
  months: string[],
  partitions: string[],
  complete: boolean,
): MonthlyTableRow[] {
  const index = new Map<string, MonthlyPoint>()
  for (const point of points) {
    const month = monthKey(point.month)
    if (month) index.set(`${month}|${point.disclosure}`, point)
  }
  return months.flatMap((month) =>
    partitions.map((disclosure): MonthlyTableRow => {
      const point = index.get(`${month}|${disclosure}`)
      if (!point) {
        const state = complete ? 'missing' : 'pending'
        return { month, disclosure, state, count: null, amount: null, reason: null, coverage: null }
      }
      const observed = point.state === 'observed'
      return {
        month,
        disclosure,
        state: observed ? 'observed' : point.state === 'censored' ? 'censored' : 'unobserved',
        count: observed ? point.count : null,
        amount: observed ? point.amount : null,
        reason: point.reason,
        coverage: point.coverage,
      }
    }),
  )
}

export type MonthlyChartRow = { month: string; label: string } & Record<string, number | string | null>

/** Рядки графіка: значення лише для спостережених місяців, інакше null, щоб стовпчика не було. */
export function monthlyChartRows(rows: MonthlyTableRow[], months: string[], partitions: string[]): MonthlyChartRow[] {
  return months.map((month) => {
    const [year, displayMonth] = month.split('-') as [string, string]
    const row: MonthlyChartRow = { month, label: `${displayMonth}.${year.slice(-SHORT_YEAR_DIGITS)}` }
    for (const disclosure of partitions) {
      const cell = rows.find((item) => item.month === month && item.disclosure === disclosure)
      row[disclosure] = cell?.state === 'observed' ? cell.count : null
    }
    return row
  })
}

/** Остаточне сортування після повного завантаження: кількість за спаданням, потім (CPV, розкриття). */
export function sortGroups(groups: StatsGroup[]): StatsGroup[] {
  return [...groups].sort(
    (left, right) =>
      right.count - left.count || left.key.localeCompare(right.key) || left.disclosure.localeCompare(right.disclosure),
  )
}

/** Різні знаменники не підсумовуються; повертаються унікальні значення. */
export function distinctDenominators(groups: StatsGroup[]): number[] {
  return [...new Set(groups.map((group) => group.denominator))].sort((a, b) => a - b)
}

export function share(count: number, denominator: number): number | null {
  return denominator > 0 ? count / denominator : null
}

/** Причина виключення з API вже українською; код розкриття на початку замінюється підписом. */
export function describeExclusion(reason: string, labels: Record<string, string>): string {
  const separator = reason.indexOf(': ')
  if (separator < 0) return reason
  const code = reason.slice(0, separator)
  const tail = reason.slice(separator)
  // Заголовок списку вже каже «виключено з порівняння», тож типовий хвіст сервера не повторюємо.
  return `${labels[code] ?? code}${tail === ': виключено з порівнянної сукупності' ? '' : tail}`
}

export function cpvLabel(key: string, name?: string | null): string {
  if (key === 'unknown') return 'Розділ невідомий'
  return name ? `${key} · ${name}` : key
}

/** Чи суми цього рядка відомі не для всіх процедур; тоді поруч показується покриття. */
export function partialCoverage(coverage: Coverage | null): Coverage | null {
  return coverage && (coverage.status !== 'complete' || coverage.observed < coverage.eligible) ? coverage : null
}
