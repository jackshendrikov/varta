import { describe, expect, it } from 'vitest'
import {
  applyTenderFilters,
  compareDecimal,
  defaultTenderFilters,
  filtersKey,
  parseTenderFilters,
  toTenderQuery,
  validateTenderFilters,
} from './filters'

describe('фільтри стрічки в адресі', () => {
  it('відкидає неіснуючі календарні дати та приймає високосний день', () => {
    const invalid = parseTenderFilters(new URLSearchParams('date_from=2023-02-29&date_to=2024-13-45'))
    expect(invalid.dateFrom).toBe('')
    expect(invalid.dateTo).toBe('')
    const leap = parseTenderFilters(new URLSearchParams('date_from=2024-02-29'))
    expect(leap.dateFrom).toBe('2024-02-29')
    const errors = validateTenderFilters({ ...defaultTenderFilters, dateFrom: '2024-02-30' })
    expect(errors.dateFrom).toBe('Початкова дата не існує.')
  })
  it('відновлює той самий відбір після читання адреси', () => {
    const params = new URLSearchParams(
      'population=scored&buyer_id=00012345&date_from=2024-01-01&date_to=2024-12-31&cpv=' +
        '09130&amount_min=1000.50&score_min=0.25&diversify=buyer',
    )
    const filters = parseTenderFilters(params)
    expect(filters.buyerId).toBe('00012345')
    expect(filters.diversify).toBe(true)
    // Диверсифікація за замовником типова для оцінених, тож в адресі лишається лише її вимкнення.
    expect(applyTenderFilters(new URLSearchParams(), filters).toString()).toBe(
      'buyer_id=00012345&date_from=2024-01-01&date_to=2024-12-31&cpv=09130&amount_min=1' + '000.50&score_min=0.25',
    )
  })

  it('типово діверсифікує оцінені за замовником і сортує за процентилем', () => {
    const filters = parseTenderFilters(new URLSearchParams())
    expect(filters.diversify).toBe(true)
    const query = toTenderQuery(filters, { cursor: null, datasetId: null })
    expect(query.diversify).toBe('buyer')
    expect(query.sort).toBe('percentile_desc')
    expect(query).not.toHaveProperty('per_buyer')
    expect(query.priority_band).toBeNull()
  })

  it('для одного замовника не обмежує кількість його процедур', () => {
    const filters = parseTenderFilters(new URLSearchParams('buyer_id=00012345&per_buyer=3'))
    const query = toTenderQuery(filters, { cursor: null, datasetId: null })
    expect(query.diversify).toBe('none')
    expect(query).not.toHaveProperty('per_buyer')
  })

  it('без страт у публікації надсилає порядок за балом і не надсилає групу пріоритету', () => {
    const filters = parseTenderFilters(new URLSearchParams('priority_band=A'))
    const query = toTenderQuery(filters, { cursor: null, datasetId: null }, false)
    expect(query.sort).toBe('score_desc')
    expect(query.priority_band).toBeNull()
  })

  it('вимкнену диверсифікацію пише в адресу явно й надсилає як none', () => {
    const filters = parseTenderFilters(new URLSearchParams('diversify=none&per_buyer=2'))
    expect(filters.diversify).toBe(false)
    expect(applyTenderFilters(new URLSearchParams(), filters).toString()).toBe('diversify=none')
    expect(toTenderQuery(filters, { cursor: null, datasetId: null }).diversify).toBe('none')
  })

  it('передає групу пріоритету, кількість від замовника й порядок за балом', () => {
    const params = new URLSearchParams('priority_band=B&per_buyer=2&sort=score_desc')
    const filters = parseTenderFilters(params)
    const query = toTenderQuery(filters, { cursor: null, datasetId: null })
    expect(query).toMatchObject({ priority_band: 'B', per_buyer: 2, sort: 'score_desc', diversify: 'buyer' })
    expect(applyTenderFilters(new URLSearchParams(), filters).toString()).toBe(
      'per_buyer=2&sort=score_desc&priority_band=B',
    )
  })

  it('відкидає невідомі групи, кількості й порядок', () => {
    const filters = parseTenderFilters(new URLSearchParams('priority_band=D&per_buyer=11&sort=date_desc'))
    expect(filters.priorityBand).toBe('')
    expect(filters.perBuyer).toBe('')
    expect(filters.sort).toBe('')
  })

  it('відкидає некоректні значення замість надсилання їх в API', () => {
    const filters = parseTenderFilters(
      new URLSearchParams('population=other&cpv=0913&category=cars&date_from=2024/01/01&score_min=1.5'),
    )
    expect(filters.population).toBe('scored')
    expect(filters.cpv).toBe('')
    expect(filters.category).toBe('')
    expect(filters.dateFrom).toBe('')
    expect(filters.scoreMin).toBe('')
  })

  it('прибирає оцінкові фільтри з каталогу, бо API відповідає 422', () => {
    const filters = parseTenderFilters(
      new URLSearchParams('population=catalog&diversify=buyer&score_min=0.5&priority_band=A&sort=score_desc'),
    )
    expect(filters.diversify).toBe(false)
    expect(filters.scoreMin).toBe('')
    const query = toTenderQuery(filters, { cursor: null, datasetId: null })
    expect(query.diversify).toBe('none')
    expect(query.score_min).toBeNull()
    expect(query.sort).toBe('date_desc')
    expect(query.priority_band).toBeNull()
  })

  it('змінює ключ кешу при будь-якій зміні фільтрів, тож курсор скидається', () => {
    const base = { ...defaultTenderFilters, cpv: '09130' }
    const changed = { ...base, region: 'unknown' }
    expect(filtersKey(base)).not.toBe(filtersKey(changed))
  })

  it('порівнює суми як десяткові рядки без втрати точності', () => {
    const errors = validateTenderFilters({
      ...defaultTenderFilters,
      amountMin: '9007199254740993',
      amountMax: '9007199254740992',
    })
    expect(errors.amountMax).toBeDefined()
    expect(compareDecimal('10.50', '10.5')).toBe(0)
    expect(compareDecimal('100', '99.99')).toBeGreaterThan(0)
  })

  it('не додає в адресу значення за замовчуванням', () => {
    expect(applyTenderFilters(new URLSearchParams(), defaultTenderFilters).toString()).toBe('')
  })

  it('зберігає сторонні параметри адреси, зокрема відкриту картку', () => {
    const current = new URLSearchParams('tender=abc&q=old')
    const next = applyTenderFilters(current, {
      ...defaultTenderFilters,
      q: 'new',
    })
    expect(next.get('tender')).toBe('abc')
    expect(next.get('q')).toBe('new')
  })
})

describe('перевірка полів відбору', () => {
  it('повідомляє про обернений діапазон дат і сум', () => {
    const errors = validateTenderFilters({
      ...defaultTenderFilters,
      dateFrom: '2024-05-01',
      dateTo: '2024-04-01',
      amountMin: '500',
      amountMax: '100',
    })
    expect(errors.dateTo).toBeDefined()
    expect(errors.amountMax).toBeDefined()
  })

  it('не вважає порожні необов’язкові поля помилкою', () => {
    expect(validateTenderFilters(defaultTenderFilters)).toEqual({})
  })
})

describe('фільтри статусу, збагачення та індикаторів', () => {
  it('зберігає нові фільтри в адресі й передає їх в API', () => {
    const params = new URLSearchParams(
      'procurement_method_type=reporting&enriched=false&monitoring_status=active&indica' +
        'tor=price_ratio&indicator_state=signal',
    )
    const filters = parseTenderFilters(params)
    expect(filters.enriched).toBe('false')
    const query = toTenderQuery(filters, { cursor: null, datasetId: null })
    expect(query.procurement_method_type).toBe('reporting')
    expect(query.enriched).toBe(false)
    expect(query.monitoring_status).toBe('active')
    expect(query.indicator).toBe('price_ratio')
    expect(query.indicator_state).toBe('signal')
    expect(applyTenderFilters(new URLSearchParams(), filters).toString()).toBe(params.toString())
  })

  it('відкидає невідомий статус моніторингу й стан без індикатора', () => {
    const filters = parseTenderFilters(new URLSearchParams('monitoring_status=whatever&indicator_state=signal'))
    expect(filters.monitoringStatus).toBe('')
    expect(
      applyTenderFilters(new URLSearchParams(), {
        ...filters,
        indicatorState: 'signal',
      }).has('indicator_state'),
    ).toBe(false)
    expect(
      validateTenderFilters({
        ...defaultTenderFilters,
        indicatorState: 'signal',
      }).indicator,
    ).toBeDefined()
  })
})
