import { describe, expect, it } from 'vitest'
import { AttemptKey } from './idempotency'

describe('AttemptKey', () => {
  it('повертає той самий ключ для того самого змісту', () => {
    const attempt = new AttemptKey()
    expect(attempt.keyFor({ a: 1 })).toBe(attempt.keyFor({ a: 1 }))
  })

  it('видає новий ключ, коли зміст змінився', () => {
    const attempt = new AttemptKey()
    const first = attempt.keyFor({ reason: 'один' })
    expect(attempt.keyFor({ reason: 'інший' })).not.toBe(first)
  })

  it('після reset наступний запис отримує новий ключ навіть з тим самим змістом', () => {
    const attempt = new AttemptKey()
    const first = attempt.keyFor({ a: 1 })
    attempt.reset()
    expect(attempt.keyFor({ a: 1 })).not.toBe(first)
  })

  it('ключ підходить під контракт API: видимі ASCII без пробілів, до 256 символів', () => {
    const key = new AttemptKey().keyFor({})
    expect(key).toMatch(/^[\x21-\x7e]{1,256}$/)
  })
})
