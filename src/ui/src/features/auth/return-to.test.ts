import { describe, expect, it } from 'vitest'
import { safeReturnTo } from './return-to'

describe('повернення після входу', () => {
  it('приймає внутрішній шлях з параметрами', () => {
    expect(safeReturnTo('/tenders?buyer_id=1&population=scored')).toBe(
      '/tenders?buyer_id=1&population=scored',
    )
  })

  it('відкидає зовнішні адреси та протокол-відносні шляхи', () => {
    expect(safeReturnTo('https://example.com/evil')).toBe('/dashboard')
    expect(safeReturnTo('//example.com')).toBe('/dashboard')
    expect(safeReturnTo(null)).toBe('/dashboard')
  })

  it('відхиляє керуючі символи та зворотний слеш, які браузер перетворює на шлях назовні', () => {
    expect(safeReturnTo('/\t/evil.example')).toBe('/dashboard')
    expect(safeReturnTo('/\\evil.example')).toBe('/dashboard')
  })

  it('не повертає на сторінку входу, щоб не зациклити переадресацію', () => {
    expect(safeReturnTo('/login?returnTo=%2Ftenders')).toBe('/dashboard')
  })
})
