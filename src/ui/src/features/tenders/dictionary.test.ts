import { describe, expect, it } from 'vitest'
import { buildDictionary } from './dictionary'
import { tenderSubject, tenderSubline, tenderTitle } from './format'

const known = { observed: 1, eligible: 1, unit: 'dictionary_entries', status: 'complete' as const, reason: null }
const unknown = { ...known, observed: 0, status: 'partial' as const }

const dimensions = [
  {
    id: 'cpv',
    label: 'CPV',
    values: [
      { value: '09000', label: 'Нафтопродукти, паливо, електроенергія та інші джерела енергії', coverage: known },
      { value: '09132', label: 'Бензин', coverage: known },
      // Без назви в словнику сервер повторює код; такий підпис назвою не вважається.
      { value: '99999', label: '99999', coverage: unknown },
    ],
  },
  {
    id: 'region',
    label: 'Регіон',
    values: [
      { value: 'Одеська область', label: 'Одеська область', coverage: known },
      { value: '0000000', label: '0000000', coverage: unknown },
    ],
  },
]

describe('довідник назв', () => {
  it('дає назву коду CPV і розділу з двох цифр, а для коду без назви повертає null', () => {
    const dictionary = buildDictionary(dimensions)

    expect(dictionary.cpvName('09132')).toBe('Бензин')
    expect(dictionary.cpvDivisionName('09')).toBe('Нафтопродукти, паливо, електроенергія та інші джерела енергії')
    expect(dictionary.cpvName('99999')).toBeNull()
    expect(dictionary.cpvName(null)).toBeNull()
    expect(dictionary.cpvDivisionName('unknown')).toBeNull()
  })

  it('показує лише відомі регіони, а службові значення й порожній рядок приховує', () => {
    const dictionary = buildDictionary(dimensions)

    expect(dictionary.regionName('Одеська область')).toBe('Одеська область')
    expect(dictionary.regionName('0000000')).toBeNull()
    expect(dictionary.regionName('  ')).toBeNull()
    expect(dictionary.regionName(null)).toBeNull()
  })

  it('до завантаження довідника показує регіон-текст, але не код', () => {
    const dictionary = buildDictionary(undefined)

    expect(dictionary.regionName('Київська область')).toBe('Київська область')
    expect(dictionary.regionName('000000000000000')).toBeNull()
    expect(dictionary.cpvName('09132')).toBeNull()
  })
})

describe('заголовок і предмет процедури', () => {
  const dictionary = buildDictionary(dimensions)

  it('заголовок це публічний код закупівлі, а не назва категорії CPV', () => {
    expect(tenderTitle({ title: null, cpv: '09132', code: 'UA-2025-10-21-012427-a' })).toBe('UA-2025-10-21-012427-a')
    expect(tenderTitle({ title: 'Закупівля бензину', cpv: '09132', code: 'UA-1' })).toBe('Закупівля бензину')
  })

  it('предмет бере назву зі словника CPV, а без назви показує сам код CPV', () => {
    expect(tenderSubject({ cpv: '09132', code: 'UA-1' }, dictionary)).toBe('Бензин')
    expect(tenderSubject({ cpv: '99999', code: 'UA-1' }, dictionary)).toBe('CPV 99999')
    expect(tenderSubject({ cpv: '09132', code: 'UA-1' })).toBe('CPV 09132')
    expect(tenderSubject({ cpv: null, code: 'UA-1' }, dictionary)).toBeNull()
  })

  it('підрядок додає код лише тоді, коли заголовком стала назва з даних', () => {
    expect(tenderSubline({ title: null, cpv: '09132', code: 'UA-1' }, dictionary)).toEqual(['Бензин'])
    expect(tenderSubline({ title: 'Закупівля бензину', cpv: '09132', code: 'UA-1' }, dictionary)).toEqual([
      'UA-1',
      'Бензин',
    ])
    expect(tenderSubline({ title: null, cpv: null, code: 'UA-1' }, dictionary)).toEqual([])
  })
})
