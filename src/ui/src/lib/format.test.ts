import { describe, expect, it } from 'vitest'
import { formatDate, formatMoney, formatCount } from './format'

describe('українське форматування', () => {
  it('зберігає копійки для сум поза точністю Number', () => {
    expect(
      formatMoney({ amount: '9999999999999999.99', currency: 'UAH' }),
    ).toBe('9 999 999 999 999 999,99 грн')
  })
  it('відділяє відсутнє значення від нуля', () => {
    expect(formatMoney(null)).toBe('Немає даних')
    expect(formatMoney({ amount: '0.00', currency: 'USD' })).toBe('0,00 USD')
    expect(formatCount(0)).toBe('0')
    expect(formatCount(null)).toBe('Немає даних')
  })
  it('використовує київську дату на межі доби', () => {
    expect(formatDate('2025-01-01T23:30:00Z')).toBe('02.01.2025')
    expect(formatDate(null)).toBe('Дата невідома')
  })
  it('не перетворює некоректний decimal на видиму суму', () => {
    expect(() => formatMoney({ amount: '1e6', currency: 'UAH' })).toThrow()
  })
})
