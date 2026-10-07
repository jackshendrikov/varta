import { act, render, renderHook, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { clearAllDrafts, draftKey, useDraft } from '@/features/cases/draft-store'
import { resetCsrfToken } from '@/lib/api/csrf'
import { createQueryClient } from '@/lib/query'
import { OWNER, csrfResponse, requestOf } from '@/test/api-stub'
import { LogoutButton } from './logout-button'
import { currentUserQuery } from './session'

afterEach(() => {
  clearAllDrafts()
  resetCsrfToken()
  vi.unstubAllGlobals()
})

function setup() {
  const logouts: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(requestOf(input, init).url)
      if (url.pathname === '/api/v1/auth/csrf') return csrfResponse()
      logouts.push(url.pathname)
      return new Response(null, { status: 204 })
    }),
  )
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <LogoutButton />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return logouts
}

describe('вихід із незбереженими чернетками', () => {
  it('без чернеток виходить одразу', async () => {
    const logouts = setup()
    await userEvent.click(screen.getByRole('button', { name: 'Вийти' }))
    await waitFor(() => expect(logouts).toContain('/api/v1/auth/logout'))
  })

  it('з незбереженою чернеткою питає підтвердження й не виходить, поки користувач не погодиться', async () => {
    const draft = renderHook(() => useDraft<string>(draftKey(OWNER.id, 'note', 'case-1')))
    act(() => draft.result.current.setDraft('важлива нотатка'))
    const logouts = setup()

    await userEvent.click(screen.getByRole('button', { name: 'Вийти' }))
    expect(screen.getByText(/Є незбережені чернетки/)).toBeInTheDocument()
    expect(logouts).not.toContain('/api/v1/auth/logout')

    await userEvent.click(screen.getByRole('button', { name: 'Залишитись' }))
    expect(logouts).not.toContain('/api/v1/auth/logout')
    expect(draft.result.current.draft).toBe('важлива нотатка')

    await userEvent.click(screen.getByRole('button', { name: 'Вийти' }))
    await userEvent.click(screen.getByRole('button', { name: 'Вийти без збереження' }))
    await waitFor(() => expect(logouts).toContain('/api/v1/auth/logout'))
    await waitFor(() => expect(draft.result.current.draft).toBeUndefined())
  })
})
