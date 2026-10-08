import { describe, expect, it } from 'vitest'
import { describeStratum, percentileRank } from './stratum'

describe('підпис страти', () => {
  it('розбирає код сегмента й смуги суми', () => {
    expect(describeStratum('A:50k_100k')).toBe('сегмент A · 50–100 тис. грн')
  })

  it('повертає null, коли страти немає', () => {
    expect(describeStratum(null)).toBeNull()
    expect(describeStratum(undefined)).toBeNull()
    expect(describeStratum('')).toBeNull()
  })

  it('не вигадує зміст невідомого формату', () => {
    expect(describeStratum('B:over_1m')).toBe('страта B:over_1m')
  })
})

describe('місце в страті', () => {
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
