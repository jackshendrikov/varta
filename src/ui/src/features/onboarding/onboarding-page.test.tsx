import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { OnboardingPage } from './onboarding-page'
import { createQueryClient } from '@/lib/query'
import { currentUserQuery } from '@/features/auth/session'
import { ApiFailure } from '@/lib/api/errors'
import { resetCsrfToken } from '@/lib/api/csrf'

afterEach(() => {
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('запізнілі налаштування', () => {
  it.each([false, true])(
    'не відновлює попередній профіль після завершення сесії: інший вхід=%s',
    async (anotherLogin) => {
      const client = createQueryClient()
      const profile = {
        id: 'synthetic-owner',
        email: 'synthetic@example.test',
        onboarding_completed: false,
        preferences_revision: 0,
      }
      client.setQueryData(currentUserQuery.queryKey, profile)
      let resolvePreferences!: (response: Response) => void
      vi.stubGlobal(
        'fetch',
        vi.fn((input: RequestInfo | URL) => {
          const url = input instanceof Request ? input.url : String(input)
          if (url.endsWith('/auth/csrf'))
            return Promise.resolve(
              new Response(
                JSON.stringify({
                  csrf_token: 'synthetic-token',
                  expires_at: new Date(Date.now() + 600_000).toISOString(),
                }),
              ),
            )
          return new Promise<Response>((resolve) => {
            resolvePreferences = resolve
          })
        }),
      )
      render(
        <QueryClientProvider client={client}>
          <MemoryRouter initialEntries={['/onboarding']}>
            <Routes>
              <Route path="/onboarding" element={<OnboardingPage />} />
              <Route path="/dashboard" element={<h1>Синтетичний dashboard</h1>} />
            </Routes>
          </MemoryRouter>
        </QueryClientProvider>,
      )
      await userEvent.click(screen.getByRole('button', { name: 'Пропустити' }))
      await waitFor(() => expect(resolvePreferences).toBeDefined())
      await client
        .fetchQuery({
          queryKey: ['expired'],
          queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null)),
        })
        .catch(() => undefined)
      const current = anotherLogin ? { ...profile, id: 'another-synthetic-owner' } : null
      client.setQueryData(currentUserQuery.queryKey, current)
      resolvePreferences(
        new Response(JSON.stringify({ ...profile, onboarding_completed: true, preferences_revision: 1 })),
      )
      await waitFor(() => expect(screen.getByRole('button', { name: 'Пропустити' })).toBeEnabled())
      expect(client.getQueryData(currentUserQuery.queryKey)).toEqual(current)
      expect(screen.queryByRole('heading', { name: 'Синтетичний dashboard' })).not.toBeInTheDocument()
      client.clear()
    },
  )
})
