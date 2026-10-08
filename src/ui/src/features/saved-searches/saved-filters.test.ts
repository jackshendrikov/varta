import { describe, expect, it } from 'vitest'
import { defaultTenderFilters, parseTenderFilters, toTenderQuery, type TenderFilters } from '@/features/tenders/filters'
import { describeSaved, filtersToSaved, savedToSearch } from './saved-filters'

function filters(overrides: Partial<TenderFilters>): TenderFilters {
  return { ...defaultTenderFilters, ...overrides }
}

describe('збережені фільтри', () => {
  it('записує сукупність і обмеження за замовником явно, а порожні фільтри пропускає', () => {
    expect(filtersToSaved(filters({}))).toEqual({ population: 'scored', diversify: 'buyer', per_buyer: '3' })
  })

  it('записує enriched булевим, вимкнену диверсифікацію рядком none і не додає курсор чи dataset', () => {
    const saved = filtersToSaved(filters({ enriched: 'true', diversify: false, cpv: '09130', q: 'пальне' }))
    expect(saved).toEqual({ population: 'scored', enriched: true, diversify: 'none', cpv: '09130', q: 'пальне' })
    expect(saved).not.toHaveProperty('cursor')
    expect(saved).not.toHaveProperty('dataset_id')
  })

  it('записує групу пріоритету, кількість від замовника й порядок', () => {
    const saved = filtersToSaved(filters({ priorityBand: 'A', perBuyer: '2', sort: 'score_desc' }))
    expect(saved).toEqual({
      population: 'scored',
      diversify: 'buyer',
      per_buyer: '2',
      sort: 'score_desc',
      priority_band: 'A',
    })
  })

  it('у каталозі не пише обмеження за замовником', () => {
    expect(filtersToSaved(filters({ population: 'catalog' }))).toEqual({ population: 'catalog' })
  })

  it('старий запис без diversify відновлює як необмежену видачу', () => {
    const search = savedToSearch({ population: 'scored', cpv: '09130' })
    const query = toTenderQuery(parseTenderFilters(new URLSearchParams(search)), { cursor: null, datasetId: null })
    expect(query).toMatchObject({ cpv: '09130', diversify: 'none', sort: 'score_desc' })
    expect(query).not.toHaveProperty('per_buyer')
    expect(describeSaved({ population: 'scored', cpv: '09130' })).toBe(
      'Оцінені, CPV 09130, без обмеження на замовника, за внутрішнім балом',
    )
  })

  it('старий запис з diversify=buyer відновлює як одну процедуру від замовника', () => {
    const search = savedToSearch({ population: 'scored', cpv: '09130', diversify: 'buyer' })
    const query = toTenderQuery(parseTenderFilters(new URLSearchParams(search)), { cursor: null, datasetId: null })
    expect(query).toMatchObject({ cpv: '09130', diversify: 'buyer', per_buyer: 1, sort: 'score_desc' })
  })

  it('старий запис з явним none лишається необмеженою видачею', () => {
    const query = toTenderQuery(
      parseTenderFilters(new URLSearchParams(savedToSearch({ population: 'scored', diversify: 'none' }))),
      { cursor: null, datasetId: null },
    )
    expect(query.diversify).toBe('none')
  })

  it('новий запис зберігає типові три процедури й не підміняється міграцією', () => {
    const saved = filtersToSaved(filters({ cpv: '09130' }))
    const query = toTenderQuery(parseTenderFilters(new URLSearchParams(savedToSearch(saved))), {
      cursor: null,
      datasetId: null,
    })
    expect(query.diversify).toBe('buyer')
    // Три — типова кількість сервера, тому в запит і адресу вона не потрапляє.
    expect(query).not.toHaveProperty('per_buyer')
    expect(savedToSearch(saved)).toBe('cpv=09130')
  })

  it('новий запис із вимкненим обмеженням і з іншою кількістю відновлюється без змін', () => {
    const none = toTenderQuery(
      parseTenderFilters(new URLSearchParams(savedToSearch(filtersToSaved(filters({ diversify: false }))))),
      { cursor: null, datasetId: null },
    )
    expect(none.diversify).toBe('none')
    const five = toTenderQuery(
      parseTenderFilters(new URLSearchParams(savedToSearch(filtersToSaved(filters({ perBuyer: '5' }))))),
      { cursor: null, datasetId: null },
    )
    expect(five).toMatchObject({ diversify: 'buyer', per_buyer: 5 })
  })

  it('відновлює адресу стрічки з того, що збережено', () => {
    const original = filters({ population: 'catalog', cpv: '09130', dateFrom: '2024-01-01', enriched: 'false' })
    const search = savedToSearch(filtersToSaved(original))
    const params = new URLSearchParams(search)
    expect(params.get('population')).toBe('catalog')
    expect(params.get('cpv')).toBe('09130')
    expect(params.get('date_from')).toBe('2024-01-01')
    expect(params.get('enriched')).toBe('false')
  })

  it('відкидає ключі, яких стрічка не підтримує, і некоректні значення', () => {
    const search = savedToSearch({
      population: 'scored',
      diversify: 'buyer',
      per_buyer: '3',
      sort: 'date_desc',
      segment: 'A',
      cpv: 'bad',
    })
    expect(search).toBe('')
  })

  it('не переносить поріг бала в каталог', () => {
    const search = savedToSearch({ population: 'catalog', score_min: '0.5' })
    expect(new URLSearchParams(search).has('score_min')).toBe(false)
  })

  it('описує лише задані умови', () => {
    const text = describeSaved(filtersToSaved(filters({ cpv: '09130', dateFrom: '2024-01-01' })))
    expect(text).toBe('Оцінені, CPV 09130, період 2024-01-01 – …')
  })

  it('описує нові умови стрічки без технічних кодів', () => {
    const text = describeSaved(filtersToSaved(filters({ priorityBand: 'B', perBuyer: '2', diversify: true })))
    expect(text).toBe('Оцінені, до 2 від замовника, група пріоритету B')
    expect(describeSaved(filtersToSaved(filters({ diversify: false })))).toBe('Оцінені, без обмеження на замовника')
  })

  it('не переносить порядок і групи пріоритету в каталог', () => {
    const search = savedToSearch({ population: 'catalog', priority_band: 'A', sort: 'score_desc', per_buyer: '2' })
    const params = new URLSearchParams(search)
    expect(params.has('priority_band')).toBe(false)
    expect(params.has('sort')).toBe(false)
    expect(params.has('per_buyer')).toBe(false)
  })
})
