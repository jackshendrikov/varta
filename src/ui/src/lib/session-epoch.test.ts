import { describe, expect, it } from 'vitest'
import { ApiFailure } from './api/errors'
import { createQueryClient } from './query'
import { currentUserQuery, type UserProfile } from '@/features/auth/session'
import { sessionEpoch, startNewSession } from './session-epoch'

const profile: UserProfile = {
  id: 'synthetic-owner',
  email: 'synthetic@example.test',
  onboarding_completed: true,
  preferences_revision: 0,
}

describe('покоління сесії', () => {
  it('запізніле 401 від попередньої сесії не завершує нову', async () => {
    const client = createQueryClient()
    const stale = sessionEpoch()
    startNewSession()
    const second: UserProfile = { ...profile, id: 'second-user' }
    client.setQueryData(currentUserQuery.queryKey, second)
    client.setQueryData(['cases', 'private'], { note: 'нотатка другого' })

    await client
      .fetchQuery({
        queryKey: ['tenders', 'late'],
        queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null, [], stale)),
      })
      .catch(() => undefined)

    expect(client.getQueryData(currentUserQuery.queryKey)).toEqual(second)
    expect(client.getQueryData(['cases', 'private'])).toEqual({ note: 'нотатка другого' })
    client.clear()
  })

  it('401 поточного покоління завершує сесію й саме збільшує покоління', async () => {
    const client = createQueryClient()
    client.setQueryData(currentUserQuery.queryKey, profile)
    const before = sessionEpoch()

    await client
      .fetchQuery({
        queryKey: ['tenders', 'now'],
        queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null, [], before)),
      })
      .catch(() => undefined)

    expect(client.getQueryData(currentUserQuery.queryKey)).toBeNull()
    expect(sessionEpoch()).toBeGreaterThan(before)
    client.clear()
  })
})
