import {
  FILTER_KEYS,
  applyTenderFilters,
  parseTenderFilters,
  type Disclosure,
  type TenderFilters,
} from '@/features/tenders/filters'
import { CATEGORY_LABELS, DISCLOSURE_LABELS } from '@/features/tenders/labels'

/** Обмеження назви збігається з контрактом API. */
export const SEARCH_NAME_MAX_LENGTH = 120

export type SavedFilters = Record<string, string | boolean>

/**
 * Тіло збереженого запиту: лише непорожні фільтри стрічки. Курсор, dataset і ліміт не
 * зберігаються, бо вони залежать від публікації. Сукупність записується явно.
 */
export function filtersToSaved(filters: TenderFilters): SavedFilters {
  const saved: SavedFilters = { population: filters.population }
  for (const [key, value] of applyTenderFilters(new URLSearchParams(), filters)) {
    saved[key] = key === 'enriched' ? value === 'true' : value
  }
  return saved
}

/** Адреса стрічки для збереженого запиту; невідомі або некоректні значення відкидаються. */
export function savedToSearch(saved: SavedFilters): string {
  const params = new URLSearchParams()
  for (const key of FILTER_KEYS) {
    const value = saved[key]
    if (value !== undefined && value !== '') params.set(key, String(value))
  }
  return applyTenderFilters(new URLSearchParams(), parseTenderFilters(params)).toString()
}

/** Стислий опис запиту для списку: лише те, що задано. */
export function describeSaved(saved: SavedFilters): string {
  const filters = parseTenderFilters(new URLSearchParams(savedToSearch(saved)))
  const parts = [filters.population === 'catalog' ? 'Усі завершені, у гривнях' : 'Оцінені']
  if (filters.q) parts.push(`пошук «${filters.q}»`)
  if (filters.buyerId) parts.push(`замовник ${filters.buyerId}`)
  if (filters.cpv) parts.push(`CPV ${filters.cpv}`)
  if (filters.dateFrom || filters.dateTo) parts.push(`період ${filters.dateFrom || '…'} – ${filters.dateTo || '…'}`)
  if (filters.amountMin || filters.amountMax)
    parts.push(`сума ${filters.amountMin || '…'} – ${filters.amountMax || '…'}`)
  if (filters.scoreMin) parts.push(`бал від ${filters.scoreMin}`)
  if (filters.diversify) parts.push('по одному від замовника')
  if (filters.region) parts.push(`регіон ${filters.region}`)
  if (filters.category) parts.push(CATEGORY_LABELS[filters.category] ?? 'інша категорія')
  if (filters.disclosure) parts.push(DISCLOSURE_LABELS[filters.disclosure as Disclosure] ?? 'інше розкриття')
  if (filters.enriched) parts.push(filters.enriched === 'true' ? 'із збагаченням' : 'без збагачення')
  if (filters.procurementMethodType) parts.push(`тип ${filters.procurementMethodType}`)
  if (filters.monitoringStatus) parts.push(`моніторинг: ${filters.monitoringStatus}`)
  if (filters.indicator) {
    parts.push(`індикатор ${filters.indicator}${filters.indicatorState ? ` (${filters.indicatorState})` : ''}`)
  }
  return parts.join(', ')
}
