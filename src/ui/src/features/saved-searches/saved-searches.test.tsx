import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery } from '@/features/auth/session'
import { clearAllDrafts } from '@/features/cases/draft-store'
import { defaultTenderFilters } from '@/features/tenders/filters'
import { resetCsrfToken } from '@/lib/api/csrf'
import { createQueryClient } from '@/lib/query'
import { OWNER, csrfResponse, failure, json, requestOf } from '@/test/api-stub'
import { SaveSearchForm } from './save-search-form'
import { SavedSearchesPage } from './saved-searches-page'

const SEARCH_ID = '00000000-0000-4000-8000-0000000000f1'

function saved(overrides: Record<string, unknown> = {}) {
  return {
    id: SEARCH_ID,
    name: 'Пальне, 2024',
    filters: { population: 'scored', cpv: '09130', date_from: '2024-01-01' },
    revision: 2,
    updated_at: '2026-10-01T10:00:00Z',
    ...overrides,
  }
}

type Call = { method: string; url: URL; headers: Headers; body: Record<string, unknown> | null }

function stubServer(
  options: {
    items?: unknown[]
    onWrite?: (call: Call) => Response | Promise<Response>
  } = {},
) {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const request = requestOf(input, init)
      const url = new URL(request.url)
      if (url.pathname === '/api/v1/auth/csrf') return csrfResponse()
      if (request.method === 'GET') {
        return json({ items: options.items ?? [], next_cursor: null, has_more: false })
      }
      const call: Call = {
        method: request.method,
        url,
        headers: request.headers,
        body: request.method === 'DELETE' ? null : ((await request.json()) as Record<string, unknown>),
      }
      calls.push(call)
      if (options.onWrite) return options.onWrite(call)
      return request.method === 'DELETE' ? new Response(null, { status: 204 }) : json(saved(), 201)
    }),
  )
  return calls
}

function renderWith(node: React.ReactNode) {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  clearAllDrafts()
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('збережені запити', () => {
  it('показує запит з описом умов і посиланням, що відновлює фільтри стрічки', async () => {
    stubServer({ items: [saved()] })
    renderWith(<SavedSearchesPage />)

    expect(await screen.findByText('Пальне, 2024')).toBeInTheDocument()
    expect(
      screen.getByText('Оцінені, CPV 09130, період 2024-01-01 – …, без обмеження на замовника, за внутрішнім балом'),
    ).toBeInTheDocument()
    const link = screen.getByRole('link', { name: 'Відкрити запит Пальне, 2024 у стрічці' })
    const href = link.getAttribute('href') ?? ''
    expect(new URLSearchParams(href.split('?')[1]).get('cpv')).toBe('09130')
    expect(new URLSearchParams(href.split('?')[1]).get('sort')).toBe('score_desc')
  })

  it('порожній стан пояснює, як зберегти запит', async () => {
    stubServer()
    renderWith(<SavedSearchesPage />)

    expect(await screen.findByText('Збережених запитів немає')).toBeInTheDocument()
  })

  it('перейменування надсилає очікувану редакцію', async () => {
    const calls = stubServer({ items: [saved()], onWrite: () => json(saved({ name: 'Нова назва', revision: 3 })) })
    const user = userEvent.setup()
    renderWith(<SavedSearchesPage />)

    await user.click(await screen.findByRole('button', { name: 'Перейменувати запит Пальне, 2024' }))
    const input = screen.getByLabelText('Назва запиту')
    await user.clear(input)
    await user.type(input, 'Нова назва')
    await user.click(screen.getByRole('button', { name: 'Зберегти назву' }))

    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]?.method).toBe('PATCH')
    expect(calls[0]?.body).toEqual({ name: 'Нова назва', expected_revision: 2 })
  })

  it('при конфлікті редакцій пояснює, що запит змінено', async () => {
    stubServer({ items: [saved()], onWrite: () => failure('revision_conflict', 409) })
    const user = userEvent.setup()
    renderWith(<SavedSearchesPage />)

    await user.click(await screen.findByRole('button', { name: 'Перейменувати запит Пальне, 2024' }))
    await user.type(screen.getByLabelText('Назва запиту'), '!')
    await user.click(screen.getByRole('button', { name: 'Зберегти назву' }))

    expect(await screen.findByText(/змінено в іншій вкладці/)).toBeInTheDocument()
  })

  it('видалення вимагає підтвердження й надсилає If-Match з редакцією', async () => {
    const calls = stubServer({ items: [saved()] })
    const user = userEvent.setup()
    renderWith(<SavedSearchesPage />)

    await user.click(await screen.findByRole('button', { name: 'Видалити запит Пальне, 2024' }))
    expect(calls).toHaveLength(0)
    await user.click(screen.getByRole('button', { name: 'Підтвердити видалення Пальне, 2024' }))

    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]?.method).toBe('DELETE')
    expect(calls[0]?.headers.get('if-match')).toBe('"2"')
  })

  it('видалення вже видаленого запиту не ламає сторінку', async () => {
    stubServer({ items: [saved()], onWrite: () => failure('resource_not_found', 404) })
    const user = userEvent.setup()
    renderWith(<SavedSearchesPage />)

    await user.click(await screen.findByRole('button', { name: 'Видалити запит Пальне, 2024' }))
    await user.click(screen.getByRole('button', { name: 'Підтвердити видалення Пальне, 2024' }))

    expect(await screen.findByText('Запиту вже немає. Список оновлено.')).toBeInTheDocument()
  })
})

describe('збереження поточних фільтрів', () => {
  it('надсилає назву й фільтри без курсора, а успіх показує після відповіді', async () => {
    let finish!: (response: Response) => void
    const calls = stubServer({ onWrite: () => new Promise<Response>((resolve) => (finish = resolve)) })
    const user = userEvent.setup()
    renderWith(<SaveSearchForm filters={{ ...defaultTenderFilters, cpv: '09130', enriched: 'true' }} />)

    await user.click(screen.getByRole('button', { name: 'Зберегти запит' }))
    await user.type(screen.getByLabelText('Назва запиту'), '  Пальне  ')
    await user.click(screen.getByRole('button', { name: 'Зберегти' }))

    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]?.body).toEqual({
      name: 'Пальне',
      filters: { population: 'scored', diversify: 'buyer', per_buyer: '3', cpv: '09130', enriched: true },
    })
    expect(screen.queryByText('Запит збережено на сервері.')).toBeNull()

    finish(json(saved(), 201))
    expect(await screen.findByText(/Запит збережено на сервері/)).toBeInTheDocument()
  })

  it('подвійний клік надсилає один запит', async () => {
    const calls = stubServer({ onWrite: () => new Promise<Response>(() => undefined) })
    const user = userEvent.setup()
    renderWith(<SaveSearchForm filters={defaultTenderFilters} />)

    await user.click(screen.getByRole('button', { name: 'Зберегти запит' }))
    await user.type(screen.getByLabelText('Назва запиту'), 'Один')
    await user.dblClick(screen.getByRole('button', { name: 'Зберегти' }))

    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls).toHaveLength(1)
  })

  it('не надсилає порожню назву', async () => {
    const calls = stubServer()
    const user = userEvent.setup()
    renderWith(<SaveSearchForm filters={defaultTenderFilters} />)

    await user.click(screen.getByRole('button', { name: 'Зберегти запит' }))
    await user.click(screen.getByRole('button', { name: 'Зберегти' }))

    expect(await screen.findByText('Вкажіть назву запиту.')).toBeInTheDocument()
    expect(calls).toHaveLength(0)
  })

  it('при відхиленні сервером лишає форму відкритою з поясненням', async () => {
    stubServer({ onWrite: () => failure('validation_error', 422) })
    const user = userEvent.setup()
    renderWith(<SaveSearchForm filters={defaultTenderFilters} />)

    await user.click(screen.getByRole('button', { name: 'Зберегти запит' }))
    await user.type(screen.getByLabelText('Назва запиту'), 'Назва')
    await user.click(screen.getByRole('button', { name: 'Зберегти' }))

    expect(await screen.findByText(/Сервер не прийняв цей набір фільтрів/)).toBeInTheDocument()
    expect(screen.getByLabelText('Назва запиту')).toHaveValue('Назва')
  })

  describe('чернетки збережених запитів', () => {
    it('під час збереження поле назви заблоковане, тож нові правки не губляться', async () => {
      stubServer({ onWrite: () => new Promise<Response>(() => undefined) })
      const user = userEvent.setup()
      renderWith(<SaveSearchForm filters={defaultTenderFilters} />)

      await user.click(screen.getByRole('button', { name: 'Зберегти запит' }))
      await user.type(screen.getByLabelText('Назва запиту'), 'Назва')
      await user.click(screen.getByRole('button', { name: 'Зберегти' }))

      await screen.findByRole('button', { name: 'Зберігаємо…' })
      expect(screen.getByLabelText('Назва запиту')).toBeDisabled()
    })

    it('чернетка назви переживає перемонтування й повертає форму відкритою', async () => {
      stubServer()
      const user = userEvent.setup()
      const client = createQueryClient()
      client.setQueryData(currentUserQuery.queryKey, OWNER)
      const mount = () =>
        render(
          <QueryClientProvider client={client}>
            <MemoryRouter>
              <SaveSearchForm filters={defaultTenderFilters} />
            </MemoryRouter>
          </QueryClientProvider>,
        )
      const first = mount()
      await user.click(screen.getByRole('button', { name: 'Зберегти запит' }))
      await user.type(screen.getByLabelText('Назва запиту'), 'Незбережена назва')
      first.unmount()

      mount()
      expect(screen.getByLabelText('Назва запиту')).toHaveValue('Незбережена назва')
    })

    it('чернетка нової назви запиту лишається після перемонтування, а скасування її видаляє', async () => {
      stubServer({ items: [saved()] })
      const user = userEvent.setup()
      const client = createQueryClient()
      client.setQueryData(currentUserQuery.queryKey, OWNER)
      const mount = () =>
        render(
          <QueryClientProvider client={client}>
            <MemoryRouter>
              <SavedSearchesPage />
            </MemoryRouter>
          </QueryClientProvider>,
        )
      const first = mount()
      await user.click(await screen.findByRole('button', { name: 'Перейменувати запит Пальне, 2024' }))
      await user.type(screen.getByLabelText('Назва запиту'), ' (нове)')
      first.unmount()

      mount()
      expect(await screen.findByLabelText('Назва запиту')).toHaveValue('Пальне, 2024 (нове)')
      await user.click(screen.getByRole('button', { name: 'Скасувати' }))
      expect(await screen.findByText('Пальне, 2024')).toBeInTheDocument()
    })
  })
})
