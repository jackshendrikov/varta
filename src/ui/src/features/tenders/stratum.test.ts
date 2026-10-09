import { describe, expect, it } from 'vitest'
import { describeStratum, percentileRank } from './stratum'

describe('підпис групи схожих закупівель', () => {
  it('перекладає код способу закупівлі й смуги суми людською мовою', () => {
    expect(describeStratum('A:50k_100k')).toBe('закупівлі без відкритого змагання, 50–100 тис. грн')
    expect(describeStratum('A:200k_1m')).toBe('закупівлі без відкритого змагання, 200 тис.–1 млн грн')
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

describe('місце в групі схожих закупівель', () => {
  it('округлює вниз і не виходить за 0–100', () => {
    expect(percentileRank(0.999)).toBe(99)
    expect(percentileRank(1)).toBe(100)
    expect(percentileRank(0)).toBe(0)
    expect(percentileRank(1.2)).toBe(100)
    expect(percentileRank(-0.1)).toBe(0)
  })

  it('не втрачає ціле через похибку float', () => {
    expect(percentileRank(0.29)).toBe(29)
    expect(percentileRank(0.57)).toBe(57)
  })
})
