import { describe, expect, it } from 'vitest'
import { describeFactorValue, FACTOR_HELP, isFlagRaised } from './factor-help'
import { INDICATOR_LABELS } from './indicator-labels'

const FORBIDDEN = /страт|процентил|логарифм|навчальн|словника|згладжен|дивізіон/i

describe('пояснення факторів', () => {
  it('кожен фактор з назвою має людське пояснення без службових слів', () => {
    for (const key of Object.keys(INDICATOR_LABELS)) {
      const help = FACTOR_HELP[key]
      expect(help, key).toBeDefined()
      expect(`${INDICATOR_LABELS[key]} ${help?.what} ${help?.why} ${help?.reason ?? ''}`, key).not.toMatch(FORBIDDEN)
      expect(`${help?.what}${help?.why}`, key).not.toContain('\u2014')
    }
  })

  it('прапорець: нуль це «Не зафіксовано», одиниця це «Виявлено», null це «Немає даних»', () => {
    expect(describeFactorValue('pair_first_time', 0).text).toBe('Не зафіксовано')
    expect(describeFactorValue('pair_first_time', 1).text).toBe('Виявлено')
    expect(describeFactorValue('pair_first_time', null).text).toBe('Немає даних')
  })

  it('числа показує з одиницею, зрозумілою людині', () => {
    expect(describeFactorValue('days_to_award', 12).text).toBe('12 дн.')
    expect(describeFactorValue('top_supplier_share_window', 0.45).text).toBe('45%')
    expect(describeFactorValue('amount_to_threshold_ratio', 0.98).text).toBe('98% порога')
    expect(describeFactorValue('buyer_supplier_diversity_90d', 1).text).toBe('1 постачальник')
    expect(describeFactorValue('buyer_supplier_diversity_90d', 3).text).toBe('3 постачальники')
    expect(describeFactorValue('buyer_supplier_diversity_90d', 12).text).toBe('12 постачальників')
    expect(describeFactorValue('pair_prior_value_kop_90d', 12345).text).toBe('123,45\u00a0грн')
  })

  it('масштаб суми повертає гривні з внутрішньої шкали, а не показує службове число', () => {
    expect(describeFactorValue('log_amount', Math.log1p(100000)).text).toBe('100\u00a0000 грн')
  })

  it('категорію закупівлі показує словом, невідомий ключ лишає як є', () => {
    expect(describeFactorValue('category_code', 'goods').text).toBe('Товари')
    expect(describeFactorValue('region', 'Київ').text).toBe('Київ')
  })

  it('прапорець без ознаки не є причиною, а не-прапорець завжди може бути нею', () => {
    expect(isFlagRaised('pair_first_time', 0)).toBe(false)
    expect(isFlagRaised('pair_first_time', 1)).toBe(true)
    expect(isFlagRaised('pair_first_time', null)).toBe(false)
    expect(isFlagRaised('log_amount', 11)).toBe(true)
  })
})
