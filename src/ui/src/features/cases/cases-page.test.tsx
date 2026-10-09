import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery } from '@/features/auth/session'
import { resetCsrfToken } from '@/lib/api/csrf'
import { ApiFailure } from '@/lib/api/errors'
import { createQueryClient } from '@/lib/query'
import { OWNER, csrfResponse, failure, json, makeCase, requestOf } from '@/test/api-stub'
import { CasesPage } from './cases-page'

afterEach(() => {
  resetCsrfToken()
  vi.unstubAllGlobals()
})

function Location() {
  const location = useLocation()
  return <p data-testid="location">{`${location.pathname}${location.search}`}</p>
}

function renderQueue(initial = '/cases') {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initial]}>
        <Routes>
          <Route path="/cases" element={<CasesPage />} />
        </Routes>
        <Location />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return client
}

describe('черга моїх перевірок', () => {
  it('показує перевірки зі статусом і не виводить текст нотатки', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(requestOf(input).url)
        if (url.pathname === '/api/v1/auth/csrf') return csrfResponse()
        return json({
          items: [makeCase({ status: 'in_progress', note: 'Приватна нотатка про постачальника' })],
          next_cursor: null,
          has_more: false,
        })
      }),
    )
    renderQueue()

    const link = await screen.findByRole('link', { name: 'Синтетична закупівля' })
    expect(link).toHaveAttribute('href', '/cases/00000000-0000-4000-8000-000000000001')
    const queue = within(screen.getByRole('region', { name: 'Список перевірок' }))
    expect(queue.getByText(/У роботі/)).toBeInTheDocument()
    expect(queue.getByText(/є нотатка/)).toBeInTheDocument()
    expect(screen.queryByText(/Приватна нотатка/)).toBeNull()
  })

  it('фільтр статусу йде в адресу й в запит, а курсор не переходить між фільтрами', async () => {
    const urls: URL[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(requestOf(input).url)
        if (url.pathname === '/api/v1/cases') urls.push(url)
        return json({ items: [], next_cursor: null, has_more: false })
      }),
    )
    const user = userEvent.setup()
    renderQueue()

    await screen.findByText('Перевірок поки немає')
    await user.click(screen.getByRole('button', { name: 'Завершено' }))

    await waitFor(() => expect(urls.at(-1)?.searchParams.get('status')).toBe('completed'))
    expect(urls.at(-1)?.searchParams.has('cursor')).toBe(false)
    expect(screen.getByTestId('location')).toHaveTextContent('/cases?status=completed')
    expect(screen.getByText('Немає перевірок із цим статусом.')).toBeInTheDocument()
  })

  it('ігнорує невідомий статус в адресі', async () => {
    const urls: URL[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        urls.push(new URL(requestOf(input).url))
        return json({ items: [], next_cursor: null, has_more: false })
      }),
    )
    renderQueue('/cases?status=hacked')

    await screen.findByText('Перевірок поки немає')
    expect(urls[0]?.searchParams.has('status')).toBe(false)
  })

  it('підвантажує наступну сторінку за курсором', async () => {
    const cursors: (string | null)[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(requestOf(input).url)
        if (url.pathname === '/api/v1/cases') cursors.push(url.searchParams.get('cursor'))
        return url.searchParams.get('cursor')
          ? json({ items: [makeCase({ id: 'case-2' })], next_cursor: null, has_more: false })
          : json({ items: [makeCase()], next_cursor: 'cursor-1', has_more: true })
      }),
    )
    const user = userEvent.setup()
    renderQueue()

    await user.click(await screen.findByRole('button', { name: 'Показати ще' }))

    expect(await screen.findByText('Усі записи показано.')).toBeInTheDocument()
    expect(cursors).toEqual([null, 'cursor-1'])
    expect(screen.getAllByRole('link', { name: 'Синтетична закупівля' })).toHaveLength(2)
  })

  it('показує помилку з повтором, а не порожню чергу', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => failure('database_unavailable', 503)),
    )
    renderQueue()

    expect(await screen.findByRole('button', { name: 'Спробувати знову' })).toBeInTheDocument()
    expect(screen.queryByText('Перевірок поки немає')).toBeNull()
  })

  it('другий користувач не отримує кеш першого після завершення сесії', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => json({ items: [makeCase()], next_cursor: null, has_more: false })),
    )
    const client = renderQueue()
    await screen.findByRole('link', { name: 'Синтетична закупівля' })
    expect(client.getQueryCache().findAll({ queryKey: ['cases'] })).not.toHaveLength(0)

    // Прострочена сесія очищує приватний кеш, а не лишає його наступному входу.
    await client
      .fetchQuery({
        queryKey: ['expired'],
        queryFn: () => Promise.reject(new ApiFailure(401, 'session_required', null, null)),
      })
      .catch(() => undefined)

    await waitFor(() => expect(client.getQueryCache().findAll({ queryKey: ['cases'] })).toHaveLength(0))
    expect(client.getQueryData(currentUserQuery.queryKey)).toBeNull()
  })

  it('зміна статусу додає запис в історію, і «назад» відновлює попередній фільтр', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => json({ items: [], next_cursor: null, has_more: false })),
    )
    const user = userEvent.setup()
    const client = createQueryClient()
    client.setQueryData(currentUserQuery.queryKey, OWNER)
    function Back() {
      const navigate = useNavigate()
      return <button onClick={() => void navigate(-1)}>Назад</button>
    }
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/cases']}>
          <Routes>
            <Route path="/cases" element={<CasesPage />} />
          </Routes>
          <Location />
          <Back />
        </MemoryRouter>
      </QueryClientProvider>,
    )

    await user.click(await screen.findByRole('button', { name: 'У роботі' }))
    expect(screen.getByTestId('location')).toHaveTextContent('/cases?status=in_progress')
    await user.click(screen.getByRole('button', { name: 'Назад' }))

    expect(screen.getByTestId('location')).toHaveTextContent(/^\/cases$/)
  })
})
