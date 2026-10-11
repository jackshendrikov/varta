import type { operations } from '@/lib/api/schema'

type WatchlistApiQuery = NonNullable<operations['list_watchlist_api_v1_watchlist_get']['parameters']['query']>

export const WATCHLIST_RULES = ['i1', 'i2', 'i3', 'i4'] as const
export const WATCHLIST_LEVELS = ['1', '2', '3'] as const
// Процедури до 50 тис. грн (добровільне оприлюднення) до черги не входять, тож смуги lt_50k у виборі немає.
export const WATCHLIST_AMOUNT_BANDS = ['50k_100k', '100k_200k', '200k_1m', 'ge_1m', 'unknown_amount'] as const

export type WatchlistFilters = {
  rule: '' | (typeof WATCHLIST_RULES)[number]
  level: '' | (typeof WATCHLIST_LEVELS)[number]
  amountBand: '' | (typeof WATCHLIST_AMOUNT_BANDS)[number]
  region: string
  cpv2: string
}

export const defaultWatchlistFilters: WatchlistFilters = { rule: '', level: '', amountBand: '', region: '', cpv2: '' }

const CPV2 = /^\d{2}$/

function pick<T extends string>(value: string | null, allowed: readonly T[]): T | '' {
  return allowed.find((item) => item === value) ?? ''
}

/** Фільтри з адреси; невідоме значення відкидається, щоб не отримати від сервера 422 на старе посилання. */
export function parseWatchlistFilters(params: URLSearchParams): WatchlistFilters {
  const cpv2 = (params.get('cpv2') ?? '').trim()
  return {
    rule: pick(params.get('rule'), WATCHLIST_RULES),
    level: pick(params.get('level'), WATCHLIST_LEVELS),
    amountBand: pick(params.get('amount_band'), WATCHLIST_AMOUNT_BANDS),
    region: (params.get('region') ?? '').trim(),
    cpv2: CPV2.test(cpv2) ? cpv2 : '',
  }
}

/** Адреса з лише заданими фільтрами в назвах API. */
export function watchlistSearch(filters: WatchlistFilters): URLSearchParams {
  const params = new URLSearchParams()
  if (filters.rule) params.set('rule', filters.rule)
  if (filters.level) params.set('level', filters.level)
  if (filters.amountBand) params.set('amount_band', filters.amountBand)
  if (filters.region) params.set('region', filters.region)
  if (filters.cpv2) params.set('cpv2', filters.cpv2)
  return params
}

/** Параметри запиту; без рівня сервер віддає типовий список I-1 та I-2. */
export function watchlistQuery(
  filters: WatchlistFilters,
): Pick<WatchlistApiQuery, 'rule' | 'level' | 'amount_band' | 'region' | 'cpv2'> {
  return {
    rule: filters.rule || null,
    level: filters.level ? Number(filters.level) : null,
    amount_band: filters.amountBand || null,
    region: filters.region || null,
    cpv2: filters.cpv2 || null,
  }
}

export function validateWatchlistFilters(filters: WatchlistFilters): Partial<Record<keyof WatchlistFilters, string>> {
  return filters.cpv2 && !CPV2.test(filters.cpv2) ? { cpv2: 'Дві цифри, наприклад 09' } : {}
}
