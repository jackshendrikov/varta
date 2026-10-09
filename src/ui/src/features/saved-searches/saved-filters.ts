import {
  DEFAULT_PER_BUYER,
  FILTER_KEYS,
  applyTenderFilters,
  parseTenderFilters,
  type Disclosure,
  type TenderFilters,
} from '@/features/tenders/filters'
import { INDICATOR_LABELS } from '@/features/tenders/indicator-labels'
import { CATEGORY_LABELS, DISCLOSURE_LABELS, MONITORING_STATUSES } from '@/features/tenders/labels'
import { METHOD_LABELS } from '@/features/tenders/codes'

/** Обмеження назви збігається з контрактом API. */
export const SEARCH_NAME_MAX_LENGTH = 120

export type SavedFilters = Record<string, string | boolean>

/**
 * Тіло збереженого запиту: лише непорожні фільтри стрічки. Курсор, dataset і ліміт не
 * зберігаються, бо вони залежать від публікації. Сукупність і обмеження за замовником записуються явно:
 * сервер приймає лише параметри стрічки, тож окремого поля версії немає, а нове значення відрізняється
 * від старого саме явністю `diversify` (і `per_buyer` при `buyer`).
 */
// Стани сигналу так само, як у формі фільтрів; невідомий стан не показується.
const INDICATOR_STATE_LABELS: Record<string, string> = {
  missing: 'значення невідоме',
  signal: 'спрацював',
  no_signal: 'не спрацював',
}

export function filtersToSaved(filters: TenderFilters): SavedFilters {
  const saved: SavedFilters = { population: filters.population }
  for (const [key, value] of applyTenderFilters(new URLSearchParams(), filters)) {
    saved[key] = key === 'enriched' ? value === 'true' : value
  }
  if (filters.population === 'scored') {
    saved.diversify = filters.diversify ? 'buyer' : 'none'
    if (filters.diversify) saved.per_buyer = filters.perBuyer || DEFAULT_PER_BUYER
    else delete saved.per_buyer
  }
  return saved
}

/**
 * Запис старого формату не мав типової диверсифікації: без `diversify` видача була необмеженою, а
 * `buyer` без кількості означав одну процедуру від замовника. Нові типові значення цього не змінюють.
 */
function migrateLegacy(saved: SavedFilters): SavedFilters {
  if (saved.population === 'catalog') return saved
  const diversify = saved.diversify
  const perBuyer = saved.per_buyer
  const hasPerBuyer = perBuyer !== undefined && perBuyer !== ''
  // Старий типовий порядок не записувався, тому впізнані старі записи мають відновлювати сортування за балом.
  const legacySort = saved.sort || 'score_desc'
  if (diversify === 'buyer' && !hasPerBuyer) return { ...saved, per_buyer: '1', sort: legacySort }
  if (diversify === 'buyer' || diversify === 'none') return saved
  return { ...saved, diversify: 'none', sort: legacySort }
}

/** Адреса стрічки для збереженого запиту; невідомі або некоректні значення відкидаються. */
export function savedToSearch(saved: SavedFilters): string {
  const migrated = migrateLegacy(saved)
  const params = new URLSearchParams()
  for (const key of FILTER_KEYS) {
    const value = migrated[key]
    if (value !== undefined && value !== '') params.set(key, String(value))
  }
  const filters = parseTenderFilters(params)
  // Типова кількість в адресі не пишеться, щоб ця сама видача мала одну адресу.
  const canonical = filters.perBuyer === DEFAULT_PER_BUYER ? { ...filters, perBuyer: '' } : filters
  return applyTenderFilters(new URLSearchParams(), canonical).toString()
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
  if (filters.population === 'scored') {
    if (!filters.diversify) parts.push('без обмеження на замовника')
    else if (filters.perBuyer && filters.perBuyer !== DEFAULT_PER_BUYER)
      parts.push(`до ${filters.perBuyer} від замовника`)
  }
  if (filters.priorityBand) parts.push(`група пріоритету ${filters.priorityBand}`)
  if (filters.sort === 'score_desc') parts.push('за внутрішнім балом')
  if (filters.region) parts.push(`регіон ${filters.region}`)
  if (filters.category) parts.push(CATEGORY_LABELS[filters.category] ?? 'інша категорія')
  if (filters.disclosure) parts.push(DISCLOSURE_LABELS[filters.disclosure as Disclosure] ?? 'інше розкриття')
  if (filters.enriched) {
    parts.push(filters.enriched === 'true' ? 'з додатковими даними Prozorro' : 'без додаткових даних Prozorro')
  }
  if (filters.procurementMethodType) {
    parts.push(METHOD_LABELS[filters.procurementMethodType] ?? `спосіб ${filters.procurementMethodType}`)
  }
  if (filters.monitoringStatus) {
    const status = MONITORING_STATUSES[filters.monitoringStatus as keyof typeof MONITORING_STATUSES]
    parts.push(`моніторинг: ${status ? status.toLowerCase() : filters.monitoringStatus}`)
  }
  if (filters.indicator) {
    const state = filters.indicatorState ? INDICATOR_STATE_LABELS[filters.indicatorState] : undefined
    parts.push(`сигнал «${INDICATOR_LABELS[filters.indicator] ?? filters.indicator}»${state ? ` (${state})` : ''}`)
  }
  return parts.join(', ')
}
