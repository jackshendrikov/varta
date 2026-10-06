import { afterEach, describe, expect, it, vi } from 'vitest'
import { getCsrfToken, resetCsrfToken } from './csrf'

afterEach(() => {
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('прив’язка CSRF до сесії', () => {
  it('відхиляє запізнілий токен після reset і зберігає токен нової сесії', async () => {
    resetCsrfToken()
    let resolveOld!: (response: Response) => void
    const response = (token: string) =>
      new Response(
        JSON.stringify({
          csrf_token: token,
          expires_at: new Date(Date.now() + 600_000).toISOString(),
        }),
      )
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockImplementationOnce(
          () =>
            new Promise<Response>((resolve) => {
              resolveOld = resolve
            }),
        )
        .mockResolvedValueOnce(response('new-synthetic-token')),
    )
    const old = getCsrfToken()
    const oldRejected = expect(old).rejects.toMatchObject({ status: 403 })
    resetCsrfToken()
    expect(await getCsrfToken()).toBe('new-synthetic-token')
    resolveOld(response('old-synthetic-token'))
    await oldRejected
    expect(await getCsrfToken()).toBe('new-synthetic-token')
  })
})
