import { describe, expect, it } from 'vitest'
import {
  defaultWatchlistFilters,
  parseWatchlistFilters,
  validateWatchlistFilters,
  watchlistQuery,
  watchlistSearch,
} from './filters'

describe('фільтри черги в адресі', () => {
  it('читає всі фільтри з адреси в назвах API', () => {
    const filters = parseWatchlistFilters(
      new URLSearchParams('rule=i2&level=3&amount_band=50k_100k&region=Київ&cpv2=09'),
    )
    expect(filters).toEqual({ rule: 'i2', level: '3', amountBand: '50k_100k', region: 'Київ', cpv2: '09' })
  })

  it('відкидає невідомі значення, а не передає їх серверу', () => {
    const filters = parseWatchlistFilters(new URLSearchParams('rule=i9&level=4&amount_band=lt_50k&cpv2=9&region=%20'))
    expect(filters).toEqual(defaultWatchlistFilters)
  })

  it('пише в адресу лише задані фільтри', () => {
    expect(watchlistSearch({ ...defaultWatchlistFilters, level: '3', cpv2: '45' }).toString()).toBe('level=3&cpv2=45')
    expect(watchlistSearch(defaultWatchlistFilters).toString()).toBe('')
  })

  it('без рівня не передає його серверу: типовий список вирішує сервер', () => {
    expect(watchlistQuery(defaultWatchlistFilters)).toEqual({
      rule: null,
      level: null,
      amount_band: null,
      region: null,
      cpv2: null,
    })
    expect(watchlistQuery({ ...defaultWatchlistFilters, level: '1', rule: 'i4' })).toMatchObject({
      level: 1,
      rule: 'i4',
    })
  })

  it('розділ CPV має рівно дві цифри', () => {
    expect(validateWatchlistFilters({ ...defaultWatchlistFilters, cpv2: '9' })).toEqual({
      cpv2: 'Дві цифри, наприклад 09',
    })
    expect(validateWatchlistFilters({ ...defaultWatchlistFilters, cpv2: '0913' })).toEqual({
      cpv2: 'Дві цифри, наприклад 09',
    })
    expect(validateWatchlistFilters({ ...defaultWatchlistFilters, cpv2: '09' })).toEqual({})
    expect(validateWatchlistFilters(defaultWatchlistFilters)).toEqual({})
  })
})
