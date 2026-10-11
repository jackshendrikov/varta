import { describe, expect, it } from 'vitest'
import { describeStratum, sharePlacedBelow } from './stratum'

describe('підпис групи схожих закупівель', () => {
  it('перекладає код способу закупівлі й смуги суми людською мовою', () => {
    expect(describeStratum('A:50k_100k')).toBe('закупівлі без відкритого змагання, 50-100 тис. грн')
    expect(describeStratum('A:200k_1m')).toBe('закупівлі без відкритого змагання, 200 тис.-1 млн грн')
    expect(describeStratum('A:ge_1m')).toBe('закупівлі без відкритого змагання, від 1 млн грн')
    expect(describeStratum('A:unknown_amount')).toBe('закупівлі без відкритого змагання, сума невідома')
  })

  it('повертає null, коли групи немає', () => {
    expect(describeStratum(null)).toBeNull()
    expect(describeStratum(undefined)).toBeNull()
    expect(describeStratum('')).toBeNull()
  })

  it('не вигадує зміст невідомого формату', () => {
    expect(describeStratum('B:over_1m')).toBeNull()
    expect(describeStratum('Z:50k_100k')).toBeNull()
  })
})

describe('частка процедур близької суми, вище за які стоїть процедура', () => {
  it.each([
    [0, '0%'],
    [0.01, '1%'],
    [0.5, '50%'],
    [0.99, '99%'],
    [0.999, '99%'],
  ])('процентиль %s дає «%s» без округлення вгору', (percentile, expected) => {
    expect(sharePlacedBelow(percentile)).toBe(expected)
  })

  it('на самому верху не обіцяє «вище, ніж у 100%», а каже «99% і більше»', () => {
    expect(sharePlacedBelow(1)).toBe('99% і більше')
  })

  it('не виходить за межі 0-100 і не втрачає ціле через похибку float', () => {
    expect(sharePlacedBelow(1.2)).toBe('99% і більше')
    expect(sharePlacedBelow(-0.1)).toBe('0%')
    expect(sharePlacedBelow(0.29)).toBe('29%')
    expect(sharePlacedBelow(0.57)).toBe('57%')
  })
})
