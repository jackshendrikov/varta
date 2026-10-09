import type { paths } from '@/lib/api/schema'
import { isCpv, isRealDate } from '@/lib/filter-values'

export type Population = 'scored' | 'catalog'
export type Category = 'goods' | 'services' | 'works'
export type Disclosure = 'mandatory' | 'voluntary' | 'deferred'
export type IndicatorState = 'observed' | 'missing' | 'signal' | 'no_signal'
export type PriorityBand = 'A' | 'B' | 'C'

// Кількості, які пропонує перемикач; сервер приймає 1-10, але сторінка не плодить довільних значень.
export const PER_BUYER_OPTIONS = ['1', '2', '3', '5', '10'] as const
export const DEFAULT_PER_BUYER = '3'

export const MONITORING_STATUSES = [
  'active',
  'addressed',
  'declined',
  'completed',
  'closed',
  'stopped',
  'cancelled',
  'draft',
  'unknown',
] as const

export type TenderFilters = {
  population: Population
  q: string
  buyerId: string
  dateFrom: string
  dateTo: string
  region: string
  cpv: string
  category: string
  disclosure: string
  amountMin: string
  amountMax: string
  scoreMin: string
  // Типово увімкнено для оцінених, як на сервері; вимкнення передається явно.
  diversify: boolean
  // "" - типова кількість процедур від одного замовника
  perBuyer: string
  // "" - за позицією серед схожих за сумою, "score_desc" - за внутрішнім балом моделі
  sort: string
  // "" - будь-яка група пріоритету
  priorityBand: string
  procurementMethodType: string
  // "" - без обмеження, "true"/"false" - відповідає полю enriched
  enriched: string
  monitoringStatus: string
  indicator: string
  indicatorState: string
}

type TenderQuery = NonNullable<paths['/api/v1/tenders']['get']['parameters']['query']>

// Ключі URL збігаються з параметрами API, щоб адреса читалася без перекладу.
export const FILTER_KEYS = [
  'population',
  'q',
  'buyer_id',
  'date_from',
  'date_to',
  'region',
  'cpv',
  'category',
  'disclosure',
  'amount_min',
  'amount_max',
  'score_min',
  'diversify',
  'per_buyer',
  'sort',
  'priority_band',
  'procurement_method_type',
  'enriched',
  'monitoring_status',
  'indicator',
  'indicator_state',
] as const

const CATEGORIES: readonly string[] = ['goods', 'services', 'works']
const DISCLOSURES: readonly string[] = ['mandatory', 'voluntary', 'deferred']
const INDICATOR_STATES: readonly string[] = ['observed', 'missing', 'signal', 'no_signal']
const PRIORITY_BANDS: readonly string[] = ['A', 'B', 'C']
const AMOUNT_PATTERN = /^\d{1,16}(\.\d{1,2})?$/

export const defaultTenderFilters: TenderFilters = {
  population: 'scored',
  q: '',
  buyerId: '',
  dateFrom: '',
  dateTo: '',
  region: '',
  cpv: '',
  category: '',
  disclosure: '',
  amountMin: '',
  amountMax: '',
  scoreMin: '',
  diversify: true,
  perBuyer: '',
  sort: '',
  priorityBand: '',
  procurementMethodType: '',
  enriched: '',
  monitoringStatus: '',
  indicator: '',
  indicatorState: '',
}

/** Читає фільтри з адреси; некоректні значення відкидаються, а не надсилаються в API. */
export function parseTenderFilters(params: URLSearchParams): TenderFilters {
  const population = params.get('population') === 'catalog' ? 'catalog' : 'scored'
  const isScored = population === 'scored'
  const scoreMin = params.get('score_min') ?? ''
  const validScore = isScored && isUnitInterval(scoreMin) ? scoreMin : ''
  return {
    population,
    q: (params.get('q') ?? '').trim().slice(0, 200),
    buyerId: (params.get('buyer_id') ?? '').slice(0, 256),
    dateFrom: pickDate(params.get('date_from')),
    dateTo: pickDate(params.get('date_to')),
    region: (params.get('region') ?? '').slice(0, 256),
    cpv: pick(params.get('cpv'), /^\d{5}$/),
    category: pickOne(params.get('category'), CATEGORIES),
    disclosure: pickOne(params.get('disclosure'), DISCLOSURES),
    amountMin: pick(params.get('amount_min'), AMOUNT_PATTERN),
    amountMax: pick(params.get('amount_max'), AMOUNT_PATTERN),
    scoreMin: validScore,
    // Диверсифікація, сортування й групи пріоритету є лише в оціненій сукупності.
    diversify: isScored && params.get('diversify') !== 'none',
    perBuyer: isScored ? pickOne(params.get('per_buyer'), PER_BUYER_OPTIONS) : '',
    sort: isScored ? pickOne(params.get('sort'), ['score_desc']) : '',
    priorityBand: isScored ? pickOne(params.get('priority_band'), PRIORITY_BANDS) : '',
    procurementMethodType: (params.get('procurement_method_type') ?? '').slice(0, 256),
    enriched: pickOne(params.get('enriched'), ['true', 'false']),
    monitoringStatus: pickOne(params.get('monitoring_status'), MONITORING_STATUSES),
    indicator: (params.get('indicator') ?? '').slice(0, 256),
    indicatorState: pickOne(params.get('indicator_state'), INDICATOR_STATES),
  }
}

/** Повертає в адресу лише параметри, що відрізняються від значень за замовчуванням. */
export function applyTenderFilters(current: URLSearchParams, filters: TenderFilters): URLSearchParams {
  const next = new URLSearchParams(current)
  for (const key of FILTER_KEYS) next.delete(key)
  const entries: [string, string][] = [
    ['population', filters.population === 'catalog' ? 'catalog' : ''],
    ['q', filters.q],
    ['buyer_id', filters.buyerId],
    ['date_from', filters.dateFrom],
    ['date_to', filters.dateTo],
    ['region', filters.region],
    ['cpv', filters.cpv],
    ['category', filters.category],
    ['disclosure', filters.disclosure],
    ['amount_min', filters.amountMin],
    ['amount_max', filters.amountMax],
    ['score_min', filters.scoreMin],
    ['diversify', filters.population === 'scored' && !filters.diversify ? 'none' : ''],
    ['per_buyer', filters.population === 'scored' && filters.diversify ? filters.perBuyer : ''],
    ['sort', filters.population === 'scored' ? filters.sort : ''],
    ['priority_band', filters.population === 'scored' ? filters.priorityBand : ''],
    ['procurement_method_type', filters.procurementMethodType],
    ['enriched', filters.enriched],
    ['monitoring_status', filters.monitoringStatus],
    ['indicator', filters.indicator],
    // Стан індикатора без назви індикатора не має сенсу, тому пишемо лише разом.
    ['indicator_state', filters.indicator ? filters.indicatorState : ''],
  ]
  for (const [key, value] of entries) {
    if (value !== '') next.set(key, value)
  }
  return next
}

/**
 * Збирає запит до API; курсор додається окремо, тому зміна фільтрів його скидає.
 * Без груп схожих закупівель у публікації порядок за позицією і групи пріоритету недоступні, тож не надсилаються.
 */
export function toTenderQuery(
  filters: TenderFilters,
  page: { cursor: string | null; datasetId: string | null },
  stratified = true,
): TenderQuery {
  const isScored = filters.population === 'scored'
  const byScore = filters.sort === 'score_desc' || !stratified
  return {
    population: filters.population,
    sort: isScored ? (byScore ? 'score_desc' : 'percentile_desc') : 'date_desc',
    // Усередині одного замовника обмеження «по N на замовника» позбавило б його список процедур.
    diversify: isScored && filters.diversify && !filters.buyerId ? 'buyer' : 'none',
    ...(isScored && filters.diversify && !filters.buyerId && filters.perBuyer
      ? { per_buyer: Number(filters.perBuyer) }
      : {}),
    limit: 100,
    cursor: page.cursor,
    dataset_id: page.datasetId,
    q: filters.q || null,
    buyer_id: filters.buyerId || null,
    date_from: filters.dateFrom || null,
    date_to: filters.dateTo || null,
    region: filters.region || null,
    cpv: filters.cpv || null,
    category: (filters.category || null) as Category | null,
    disclosure: (filters.disclosure || null) as Disclosure | null,
    amount_min: filters.amountMin || null,
    amount_max: filters.amountMax || null,
    score_min: isScored && filters.scoreMin ? filters.scoreMin : null,
    priority_band: isScored && stratified ? ((filters.priorityBand || null) as PriorityBand | null) : null,
    procurement_method_type: filters.procurementMethodType || null,
    enriched: filters.enriched === '' ? null : filters.enriched === 'true',
    monitoring_status: filters.monitoringStatus || null,
    indicator: filters.indicator || null,
    indicator_state: filters.indicator ? ((filters.indicatorState || 'observed') as IndicatorState) : null,
  }
}

/** Перевіряє поля форми; повертає текст помилки за ключем поля або порожній об'єкт. */
export function validateTenderFilters(filters: TenderFilters): Partial<Record<keyof TenderFilters, string>> {
  const errors: Partial<Record<keyof TenderFilters, string>> = {}
  if (filters.cpv && !isCpv(filters.cpv)) {
    errors.cpv = 'CPV складається з п’яти цифр, наприклад 09130.'
  }
  if (filters.dateFrom && !isRealDate(filters.dateFrom)) errors.dateFrom = 'Початкова дата не існує.'
  if (filters.dateTo && !isRealDate(filters.dateTo)) errors.dateTo = 'Кінцева дата не існує.'
  if (filters.dateFrom && filters.dateTo && filters.dateFrom > filters.dateTo) {
    errors.dateTo = 'Кінцева дата не може бути раніше початкової.'
  }
  if (filters.amountMin && !AMOUNT_PATTERN.test(filters.amountMin)) {
    errors.amountMin = 'Сума: число з не більш як двома десятковими знаками.'
  }
  if (filters.amountMax && !AMOUNT_PATTERN.test(filters.amountMax)) {
    errors.amountMax = 'Сума: число з не більш як двома десятковими знаками.'
  }
  if (filters.amountMin && filters.amountMax && compareDecimal(filters.amountMin, filters.amountMax) > 0) {
    errors.amountMax = 'Максимум не може бути меншим за мінімум.'
  }
  if (filters.scoreMin && !isUnitInterval(filters.scoreMin)) {
    errors.scoreMin = 'Поріг бала: число від 0 до 1.'
  }
  if (filters.indicatorState && !filters.indicator) {
    errors.indicator = 'Оберіть індикатор, для якого перевіряється стан.'
  }
  return errors
}

/** Порівнює десяткові рядки без float: великі суми не втрачають копійок. */
export function compareDecimal(left: string, right: string): number {
  const [leftInt = '0', leftFrac = ''] = left.split('.')
  const [rightInt = '0', rightFrac = ''] = right.split('.')
  const intL = leftInt.replace(/^0+(?=\d)/, '')
  const intR = rightInt.replace(/^0+(?=\d)/, '')
  if (intL.length !== intR.length) return intL.length - intR.length
  if (intL !== intR) return intL < intR ? -1 : 1
  const width = Math.max(leftFrac.length, rightFrac.length)
  const fracL = leftFrac.padEnd(width, '0')
  const fracR = rightFrac.padEnd(width, '0')
  if (fracL === fracR) return 0
  return fracL < fracR ? -1 : 1
}

/** Канонічний рядок фільтрів для ключів кешу. */
export function filtersKey(filters: TenderFilters): string {
  return applyTenderFilters(new URLSearchParams(), filters).toString()
}

function pick(value: string | null, pattern: RegExp): string {
  return value !== null && pattern.test(value) ? value : ''
}

function pickDate(value: string | null): string {
  return value !== null && isRealDate(value) ? value : ''
}

function pickOne(value: string | null, allowed: readonly string[]): string {
  return value !== null && allowed.includes(value) ? value : ''
}

function isUnitInterval(value: string): boolean {
  if (!/^(0|1|0?\.\d{1,9}|1\.0+)$/.test(value)) return false
  const number = Number(value)
  return number >= 0 && number <= 1
}
