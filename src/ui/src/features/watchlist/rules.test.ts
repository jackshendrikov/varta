import { describe, expect, it } from 'vitest'
import type { components } from '@/lib/api/schema'
import { LEVELS, RULES, explainRule, formatShareOfThreshold, unknownRules } from './rules'

type Rule = components['schemas']['WatchlistRule']

function rule(overrides: Partial<Rule> & Pick<Rule, 'code'>): Rule {
  return { name: 'Назва з API', state: 'fired', summary: 'HHI 0.41', ...overrides }
}

const money = (amount: string) => ({ amount, currency: 'UAH' })

describe('пояснення спрацьованих правил', () => {
  it('серія: кількість процедур, сума серії й поріг, якого жоден договір окремо не досягає', () => {
    const text = explainRule(
      rule({
        code: 'I1',
        series: { series_id: 's1', n_members: 4, total: money('210000.00'), member_ids: [] },
        threshold: { threshold: money('200000.00'), basis: 'series', value_to_threshold_ratio: 1.05 },
      }),
    )
    expect(text).toBe(
      'Серія з 4 процедур на 210\u00a0000,00\u00a0грн досягає порога 200\u00a0000,00\u00a0грн, ' +
        'хоча жоден договір окремо його не досягає.',
    )
  })

  it('серія з однією, двадцятьма однією й п’ятьма процедурами узгоджує відмінок', () => {
    const series = (n: number) =>
      explainRule(rule({ code: 'I1', series: { series_id: 's', n_members: n, total: null, member_ids: [] } }))
    expect(series(21)).toMatch(/^Серія з 21 процедури /)
    expect(series(5)).toMatch(/^Серія з 5 процедур /)
    expect(series(12)).toMatch(/^Серія з 12 процедур /)
  })

  it('серія без складу в даних не вигадує чисел', () => {
    expect(explainRule(rule({ code: 'I1' }))).toBe(
      'Сума серії досягає порога, хоча жоден договір окремо його не досягає; склад серії в даних не визначено.',
    )
  })

  it('сума під порогом: частка порога без округлення вгору й без пробілу перед відсотком', () => {
    const text = explainRule(
      rule({
        code: 'I2',
        threshold: { threshold: money('100000.00'), basis: 'band', value_to_threshold_ratio: 0.995 },
      }),
    )
    expect(text).toBe('Очікувана вартість становить 99,5% порога 100\u00a0000,00\u00a0грн.')
    expect(
      explainRule(
        rule({
          code: 'I2',
          threshold: { threshold: money('100000.00'), basis: 'band', value_to_threshold_ratio: 0.99999 },
        }),
      ),
    ).toContain('99,9% порога')
  })

  it('сума під порогом без відношення називає лише поріг', () => {
    expect(
      explainRule(
        rule({
          code: 'I2',
          threshold: { threshold: money('100000.00'), basis: 'band', value_to_threshold_ratio: null },
        }),
      ),
    ).toBe('Очікувана вартість лежить у межах 1% під порогом 100\u00a0000,00\u00a0грн.')
    expect(explainRule(rule({ code: 'I2' }))).toBe('Очікувана вартість лежить у межах 1% під найближчим порогом.')
  })

  it('концентрація: індекс, частка найбільшого постачальника й кількість процедур без жаргону API', () => {
    const text = explainRule(rule({ code: 'I3', buyer: { hhi: 0.412, top_supplier_share: 0.62, procedures_365d: 12 } }))
    expect(text).toBe(
      'За рік до процедури: індекс концентрації 0,41 (правило від 0,25), найбільший постачальник отримав 62% ' +
        'витрат замовника, 12 процедур замовника.',
    )
    expect(text).not.toMatch(/HHI|0\.41/)
  })

  it('концентрація без даних пояснення повертає визначення правила', () => {
    expect(
      explainRule(rule({ code: 'I3', buyer: { hhi: null, top_supplier_share: null, procedures_365d: null } })),
    ).toBe(RULES.I3.definition)
  })

  it('повторна пара: кількість договорів і нижня оцінка, коли рік обрізано відкладеним оприлюдненням', () => {
    expect(explainRule(rule({ code: 'I4', pair: { prior_count_365d: 5, censored: false } }))).toBe(
      'Замовник і постачальник уклали 5 попередніх договорів за рік до процедури (правило від 3).',
    )
    expect(explainRule(rule({ code: 'I4', pair: { prior_count_365d: 3, censored: true } }))).toBe(
      'Замовник і постачальник уклали щонайменше 3 попередні договори за рік до процедури (правило від 3). ' +
        'Частина року припала на відкладене оприлюднення, тож договорів могло бути більше.',
    )
    expect(explainRule(rule({ code: 'I4', pair: { prior_count_365d: 21, censored: null } }))).toContain(
      '21 попередній договір',
    )
  })

  it('жодне пояснення не повторює службовий текст API', () => {
    for (const code of ['I1', 'I2', 'I3', 'I4'] as const) {
      expect(explainRule(rule({ code }))).not.toContain('HHI 0.41')
    }
  })
})

describe('стани й рівні', () => {
  it('невідомі правила не прирівнюються до неспрацьованих', () => {
    expect(unknownRules({ i1: 'not_fired', i2: 'fired', i3: 'unknown', i4: 'unknown' })).toEqual(['I3', 'I4'])
    expect(unknownRules({ i1: 'not_fired', i2: 'fired', i3: 'not_fired', i4: 'fired' })).toEqual([])
  })

  it('рівні пояснюють поєднання правил, а не ймовірність', () => {
    expect(LEVELS[1].meaning).toBe('Правило порога разом із правилом постачальників')
    expect(LEVELS[2].meaning).toBe('Лише правило порога')
    expect(LEVELS[3].meaning).toBe('Лише правило постачальників')
    for (const level of Object.values(LEVELS)) expect(level.meaning).not.toMatch(/ймовірн|ризик|%/)
  })

  it('частка порога зрізається вниз до десятої частки відсотка', () => {
    expect(formatShareOfThreshold(0.995)).toBe('99,5%')
    expect(formatShareOfThreshold(1)).toBe('100%')
    expect(formatShareOfThreshold(1.99)).toBe('199%')
    expect(formatShareOfThreshold(0.29)).toBe('29%')
  })
})
