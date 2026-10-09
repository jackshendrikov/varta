import { describe, expect, it } from 'vitest'
import type { components } from '@/lib/api/schema'
import {
  cpvLabel,
  distinctDenominators,
  monthKey,
  monthRange,
  monthlyChartRows,
  monthlyTableRows,
  partialCoverage,
  partitionsFor,
  share,
  sortGroups,
} from './chart-data'

type MonthlyPoint = components['schemas']['MonthlyPoint']
type StatsGroup = components['schemas']['StatsGroup']

const coverage = { observed: 1, eligible: 1, unit: 'procedures', status: 'complete', reason: null } as const

function point(month: string, disclosure: string, count: number | null, state: MonthlyPoint['state']): MonthlyPoint {
  return { month, disclosure, count, amount: null, state, reason: null, coverage }
}

function group(key: string, disclosure: string, count: number, denominator = 100): StatsGroup {
  return { key, label: key, disclosure, numerator: count, denominator, count, amount: null, coverage }
}

describe('місяці періоду', () => {
  it('будує повний ряд місяців включно з межами й переходом через рік', () => {
    expect(monthRange('2023-11-15', '2024-02-01')).toEqual(['2023-11', '2023-12', '2024-01', '2024-02'])
  })

  it('порожній ряд для некоректного періоду', () => {
    expect(monthRange('bad', '2024-02-01')).toEqual([])
    expect(monthRange('2024-05-01', '2024-02-01')).toEqual([])
  })

  it('читає ключ із YYYY-MM і з повної дати, а невідомий формат не вгадує', () => {
    expect(monthKey('2024-03')).toBe('2024-03')
    expect(monthKey('2024-03-01')).toBe('2024-03')
    expect(monthKey('березень')).toBeNull()
    expect(monthKey('2024-00')).toBeNull()
    expect(monthKey('2024-13')).toBeNull()
  })
})

describe('місячні рядки', () => {
  const months = ['2024-01', '2024-02', '2024-03']

  it('пропущений місяць і цензурований дають null, а не нуль', () => {
    const rows = monthlyTableRows(
      [point('2024-01', 'mandatory', 5, 'observed'), point('2024-03', 'mandatory', null, 'censored')],
      months,
      ['mandatory'],
      true,
    )
    expect(rows.map((row) => row.state)).toEqual(['observed', 'missing', 'censored'])
    const chart = monthlyChartRows(rows, months, ['mandatory'])
    expect(chart.map((row) => row.mandatory)).toEqual([5, null, null])
  })

  it('справжній нуль спостережень лишається нулем', () => {
    const rows = monthlyTableRows([point('2024-01', 'mandatory', 0, 'observed')], ['2024-01'], ['mandatory'], true)
    expect(monthlyChartRows(rows, ['2024-01'], ['mandatory'])[0]?.mandatory).toBe(0)
  })

  it('кілька партицій одного місяця не змішуються', () => {
    const rows = monthlyTableRows(
      [point('2024-01', 'mandatory', 5, 'observed'), point('2024-01', 'voluntary', 2, 'observed')],
      ['2024-01'],
      ['mandatory', 'voluntary', 'deferred'],
      true,
    )
    const chart = monthlyChartRows(rows, ['2024-01'], ['mandatory', 'voluntary', 'deferred'])[0]
    expect(chart).toMatchObject({ mandatory: 5, voluntary: 2, deferred: null })
  })

  it('поки сторінки довантажуються, відсутній місяць «ще не завантажено», а не «немає запису»', () => {
    const loading = monthlyTableRows([point('2024-01', 'mandatory', 5, 'observed')], months, ['mandatory'], false)
    expect(loading.map((row) => row.state)).toEqual(['observed', 'pending', 'pending'])
    const done = monthlyTableRows([point('2024-01', 'mandatory', 5, 'observed')], months, ['mandatory'], true)
    expect(done.map((row) => row.state)).toEqual(['observed', 'missing', 'missing'])
  })

  it('стан unobserved не видається за цензурований', () => {
    const rows = monthlyTableRows([point('2024-01', 'mandatory', null, 'unobserved')], ['2024-01'], ['mandatory'], true)
    expect(rows[0]?.state).toBe('unobserved')
  })

  it('покриття рядка зберігається для позначки неповної суми', () => {
    const partial = { ...coverage, observed: 40, eligible: 100, status: 'partial' as const }
    const rows = monthlyTableRows(
      [{ ...point('2024-01', 'mandatory', 5, 'observed'), coverage: partial }],
      ['2024-01'],
      ['mandatory'],
      true,
    )
    expect(partialCoverage(rows[0]?.coverage ?? null)).toEqual(partial)
    expect(partialCoverage(coverage)).toBeNull()
  })

  it('порівнянний режим показує лише обов’язкове розкриття, повний показує усі партиції', () => {
    expect(partitionsFor([], 'comparable')).toEqual(['mandatory'])
    expect(partitionsFor([], 'all')).toEqual(['mandatory', 'voluntary', 'deferred'])
  })
})

describe('CPV', () => {
  it('сортує за кількістю, потім за (CPV, розкриття)', () => {
    const sorted = sortGroups([
      group('15', 'voluntary', 3),
      group('09', 'mandatory', 3),
      group('09', 'voluntary', 3),
      group('33', 'mandatory', 9),
    ])
    expect(sorted.map((item) => `${item.key}:${item.disclosure}`)).toEqual([
      '33:mandatory',
      '09:mandatory',
      '09:voluntary',
      '15:voluntary',
    ])
  })

  it('знаменник не підсумовується: повертаються лише унікальні значення', () => {
    expect(distinctDenominators([group('09', 'mandatory', 1, 100), group('15', 'mandatory', 2, 100)])).toEqual([100])
  })

  it('відсутній код предмета підписано, а не показано як unknown', () => {
    expect(cpvLabel('unknown')).toBe('Розділ невідомий')
    expect(cpvLabel('unknown', 'Будь-яка назва')).toBe('Розділ невідомий')
    expect(cpvLabel('09')).toBe('09')
  })

  it('додає до коду назву розділу зі словника, а без назви лишає код', () => {
    expect(cpvLabel('09', 'Нафтопродукти, паливо, електроенергія та інші джерела енергії')).toBe(
      '09 · Нафтопродукти, паливо, електроенергія та інші джерела енергії',
    )
    expect(cpvLabel('09', null)).toBe('09')
  })

  it('частка null за нульового знаменника', () => {
    expect(share(3, 0)).toBeNull()
    expect(share(1, 4)).toBe(0.25)
  })
})
