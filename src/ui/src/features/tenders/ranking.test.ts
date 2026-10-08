import { describe, expect, it } from 'vitest'
import { formatUnscoredShare, isStratified } from './ranking'

describe('ознаки ранжування публікації', () => {
  it('вважає страти доступними, якщо публікація не заявляє протилежного', () => {
    expect(isStratified(null)).toBe(true)
    expect(isStratified({})).toBe(true)
    expect(isStratified({ ranking: { stratified: true, score_revision: null, scored_share: null } })).toBe(true)
  })

  it('визнає публікацію без страт лише за явним stratified=false', () => {
    expect(isStratified({ ranking: { stratified: false, score_revision: null, scored_share: null } })).toBe(false)
  })

  it('форматує частку без бала як доповнення до частки оцінених з однією цифрою після коми', () => {
    expect(formatUnscoredShare({ ranking: { stratified: true, score_revision: null, scored_share: 0.7 } })).toBe(
      '30,0 %',
    )
    expect(formatUnscoredShare({ ranking: { stratified: true, score_revision: null, scored_share: 0.1234 } })).toBe(
      '87,7 %',
    )
  })

  it('не вигадує частку, коли покриття невідоме', () => {
    expect(formatUnscoredShare(null)).toBeNull()
    expect(formatUnscoredShare({ ranking: { stratified: true, score_revision: null, scored_share: null } })).toBeNull()
  })
})
