import { afterEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient } from './query'
import { ApiFailure } from './api/errors'
import { currentUserQuery, type UserProfile } from '@/features/auth/session'

afterEach(() => vi.unstubAllGlobals())

describe('завершення сесії', () => {
  it('очищає приватні дані після 401 на предметному запиті', async () => {
    const client = createQueryClient()
    client.setQueryData(['cases', 'private'], { note: 'синтетична приватна нотатка' })
    const profile: UserProfile = {
      id: 'synthetic-owner',
      email: 'synthetic@example.test',
      onboarding_completed: false,
      preferences_revision: 0,
    }
    client.setQueryData(currentUserQuery.queryKey, profile)
    await expect(
      client.fetchQuery({
        queryKey: ['tenders', 'expired'],
        queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null)),
      }),
    ).rejects.toBeInstanceOf(ApiFailure)
    expect(client.getQueryData(['cases', 'private'])).toBeUndefined()
    expect(client.getQueryData(currentUserQuery.queryKey)).toBeNull()
    client.clear()
  })

  it('очищає приватні дані після гостьової відповіді самого me', async () => {
    const client = createQueryClient()
    client.setQueryData(['cases', 'private'], { note: 'синтетична приватна нотатка' })
    vi.stubGlobal('fetch', () =>
      Promise.resolve(new Response(JSON.stringify({ code: 'session_required' }), { status: 401 })),
    )
    expect(await client.fetchQuery(currentUserQuery)).toBeNull()
    expect(client.getQueryData(['cases', 'private'])).toBeUndefined()
    client.clear()
  })

  it('відкидає запізнілу відповідь приватного запиту після завершення сесії', async () => {
    const client = createQueryClient()
    let resolvePrivate!: (value: object) => void
    const delayed = client
      .fetchQuery({
        queryKey: ['cases', 'pending'],
        queryFn: () =>
          new Promise<object>((resolve) => {
            resolvePrivate = resolve
          }),
      })
      .catch(() => undefined)
    await client
      .fetchQuery({
        queryKey: ['tenders', 'expired'],
        queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null)),
      })
      .catch(() => undefined)
    resolvePrivate({ note: 'синтетична приватна нотатка' })
    await delayed
    expect(client.getQueryData(['cases', 'pending'])).toBeUndefined()
    expect(client.getQueryData(currentUserQuery.queryKey)).toBeNull()
    client.clear()
  })

  it('відкидає запізнілу відповідь me після 401 іншого запиту', async () => {
    const client = createQueryClient()
    let resolveMe!: (value: UserProfile | null) => void
    const delayed = client
      .fetchQuery({
        ...currentUserQuery,
        queryFn: () =>
          new Promise<UserProfile | null>((resolve) => {
            resolveMe = resolve
          }),
      })
      .catch(() => undefined)
    await client
      .fetchQuery({
        queryKey: ['expired'],
        queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null)),
      })
      .catch(() => undefined)
    resolveMe({
      id: 'synthetic-owner',
      email: 'synthetic@example.test',
      onboarding_completed: true,
      preferences_revision: 0,
    })
    await delayed
    expect(client.getQueryData(currentUserQuery.queryKey)).toBeNull()
    client.clear()
  })
})
