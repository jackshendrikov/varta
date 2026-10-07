import { describe, expect, it } from 'vitest'
import { defaultTenderFilters, type TenderFilters } from '@/features/tenders/filters'
import { describeSaved, filtersToSaved, savedToSearch } from './saved-filters'

function filters(overrides: Partial<TenderFilters>): TenderFilters {
  return { ...defaultTenderFilters, ...overrides }
}

describe('збережені фільтри', () => {
  it('записує сукупність явно, а порожні фільтри пропускає', () => {
    expect(filtersToSaved(filters({}))).toEqual({ population: 'scored' })
  })

  it('записує enriched булевим, diversify рядком buyer і не додає курсор чи dataset', () => {
    const saved = filtersToSaved(filters({ enriched: 'true', diversify: true, cpv: '09130', q: 'пальне' }))
    expect(saved).toEqual({ population: 'scored', enriched: true, diversify: 'buyer', cpv: '09130', q: 'пальне' })
    expect(saved).not.toHaveProperty('cursor')
    expect(saved).not.toHaveProperty('dataset_id')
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
    const search = savedToSearch({ population: 'scored', sort: 'date_desc', segment: 'A', cpv: 'bad' })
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
})
