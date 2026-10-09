import { describe, expect, it, vi } from 'vitest'
import { extractLoginCode, waitForLoginCode } from './testmail'

const BODY = (code: string) => `Ваш код входу: ${code}\nКод діє 10 хв. Якщо ви не запитували його, ігноруйте лист.`
const OPTIONS = { apiKey: 'secret-key', namespace: 'ns1', tag: 'varta-a-1', since: 1_700_000_000_000, timeoutMs: 5_000 }

function reply(body: unknown, status = 200): typeof fetch {
  return vi.fn(async () => new Response(JSON.stringify(body), { status })) as unknown as typeof fetch
}

describe('extractLoginCode', () => {
  it('returns the code when the letter has the login phrase', () => {
    expect(extractLoginCode(BODY('483920'))).toBe('483920')
  })

  it('keeps leading zeros', () => {
    expect(extractLoginCode(BODY('012345'))).toBe('012345')
  })

  it('ignores other numbers in the letter', () => {
    expect(extractLoginCode('Замовлення 987654321, 10 хв.\n' + BODY('112233'))).toBe('112233')
  })

  it.each([
    ['no code', 'Ваш код входу: немає'],
    ['five digits', 'Ваш код входу: 12345\n'],
    ['seven digits', 'Ваш код входу: 1234567\n'],
    ['number without the phrase', 'Номер 123456 у листі'],
    ['non-ASCII digits', 'Ваш код входу: ١٢٣٤٥٦'],
    ['empty text', ''],
  ])('returns null for %s', (_name, text) => {
    expect(extractLoginCode(text)).toBeNull()
  })
})

describe('waitForLoginCode', () => {
  it('returns the code from a successful reply', async () => {
    const fetchImpl = reply({
      result: 'success',
      message: null,
      count: 1,
      emails: [{ text: BODY('483920'), timestamp: 5 }],
    })

    await expect(waitForLoginCode({ ...OPTIONS, fetchImpl })).resolves.toBe('483920')
  })

  it('keeps leading zeros from the letter', async () => {
    const fetchImpl = reply({ result: 'success', count: 1, emails: [{ text: BODY('012345'), timestamp: 5 }] })

    await expect(waitForLoginCode({ ...OPTIONS, fetchImpl })).resolves.toBe('012345')
  })

  it('takes the code from the newest letter regardless of order', async () => {
    const emails = [
      { text: BODY('111111'), timestamp: 10 },
      { text: BODY('222222'), timestamp: 30 },
      { text: BODY('333333'), timestamp: 20 },
    ]
    const fetchImpl = reply({ result: 'success', count: 3, emails })

    await expect(waitForLoginCode({ ...OPTIONS, fetchImpl })).resolves.toBe('222222')
  })

  it('requests exactly the expected parameters', async () => {
    const fetchImpl = reply({ result: 'success', count: 1, emails: [{ text: BODY('483920'), timestamp: 5 }] })

    await waitForLoginCode({ ...OPTIONS, fetchImpl })

    const [input, init] = vi.mocked(fetchImpl).mock.calls[0]!
    const url = new URL(String(input))
    expect(`${url.origin}${url.pathname}`).toBe('https://api.testmail.app/api/json')
    expect(Object.fromEntries(url.searchParams)).toEqual({
      apikey: 'secret-key',
      namespace: 'ns1',
      tag: 'varta-a-1',
      timestamp_from: '1700000000000',
      livequery: 'true',
    })
    expect(init?.redirect).toBe('follow')
    expect(init?.signal).toBeInstanceOf(AbortSignal)
  })

  it('fails with the API message when result is fail', async () => {
    const fetchImpl = reply({ result: 'fail', message: 'Invalid namespace', emails: [] })

    await expect(waitForLoginCode({ ...OPTIONS, fetchImpl })).rejects.toThrow(/Invalid namespace/)
  })

  it('fails when no letters arrived', async () => {
    const fetchImpl = reply({ result: 'success', count: 0, emails: [] })

    await expect(waitForLoginCode({ ...OPTIONS, fetchImpl })).rejects.toThrow(/no letters/i)
  })

  it('fails when the newest letter has no code', async () => {
    const fetchImpl = reply({ result: 'success', count: 1, emails: [{ text: 'Привіт', timestamp: 1 }] })

    await expect(waitForLoginCode({ ...OPTIONS, fetchImpl })).rejects.toThrow(/login code/i)
  })

  it('fails on a non-success HTTP status without leaking the key', async () => {
    const fetchImpl = reply({}, 500)

    const failure = await waitForLoginCode({ ...OPTIONS, fetchImpl }).catch((error: unknown) => error)

    expect(failure).toBeInstanceOf(Error)
    expect((failure as Error).message).toMatch(/500/)
    expect((failure as Error).message).not.toContain('secret-key')
  })

  it('fails with a clear error on timeout', async () => {
    const fetchImpl = ((_input: unknown, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(init.signal?.reason))
      })) as unknown as typeof fetch

    const failure = await waitForLoginCode({ ...OPTIONS, timeoutMs: 20, fetchImpl }).catch((error: unknown) => error)

    expect((failure as Error).message).toMatch(/timed out after 20 ms/)
    expect((failure as Error).message).not.toContain('secret-key')
  })
})
