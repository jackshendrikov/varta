import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { BuyersPage } from './buyers-page'

const sha = 'a'.repeat(64)

const meta = {
  dataset_id: 'dataset-1',
  model_id: 'additive_context_audit_history',
  model_artifact_sha256: sha,
  reference_id: 'reference-1',
  reference_n: 1000,
  period: {
    from: '2022-01-01',
    to: '2025-12-31',
    date_field: 'regime_date',
    timezone: 'Europe/Kyiv',
  },
  built_at: '2026-10-01T00:00:00Z',
  source_time: {
    observed_at: '2026-09-30T00:00:00Z',
    as_of: null,
    source: 'prozorro',
    unknown_reason: null,
  },
  coverage: {
    observed: 1000,
    eligible: 1000,
    unit: 'procedures',
    status: 'complete',
    reason: null,
  },
  demo: false,
}

function buyer(overrides: Record<string, unknown> = {}) {
  return {
    id: '00000001',
    name: 'Синтетичний замовник А',
    region: null,
    n_catalog: 40,
    n_scored: 20,
    n_top_1pct: 2,
    top_share: 0.1,
    smoothed_top_share: 0.0312,
    max_score: '0.912345678',
    top_amounts: [],
    total_amounts: [],
    coverage: meta.coverage,
    first_date: '2022-03-01',
    last_date: '2025-11-30',
    scope: 'published_catalog_all_currencies',
    date_from: null,
    date_to: null,
    currency: null,
    cpv: null,
    ...overrides,
  }
}

function page(items: unknown[], extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    items,
    next_cursor: null,
    has_more: false,
    dataset_id: meta.dataset_id,
    meta,
    ...extra,
  }
}

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

// Адреса з виклику fetch: openapi-fetch передає Request, а не рядок.
function callUrl(input: RequestInfo | URL) {
  return new URL(input instanceof Request ? input.url : String(input), 'http://x')
}

// Заглушка списку замовників: відповідь залежить від параметрів запиту, виклики фіксуються.
function stubBuyers(responder: (url: URL) => Response) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => responder(callUrl(input)))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage(path = '/buyers') {
  return render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/buyers" element={<BuyersPage />} />
          <Route path="/buyers/:id" element={<p>Профіль</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

// Значення q з усіх запитів до списку, у порядку відправлення.
function queriesSent(fetchMock: ReturnType<typeof vi.fn>): (string | null)[] {
  return fetchMock.mock.calls.map(([input]) => callUrl(input as RequestInfo | URL).searchParams.get('q'))
}

describe('список замовників', () => {
  it('розкриває точну довгу назву й перемикає всі назви, зберігаючи пояснення черги доступним', async () => {
    // jsdom не обчислює переноси: моделюємо назву, яка справді виходить за два рядки.
    vi.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockReturnValue(80)
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(40)
    const user = userEvent.setup()
    const name = 'КОМУНАЛЬНЕ НЕКОМЕРЦІЙНЕ ПІДПРИЄМСТВО "ЦЕНТРАЛЬНА МІСЬКА ЛІКАРНЯ" МІСЬКОЇ ТЕРИТОРІАЛЬНОЇ ГРОМАДИ'
    stubBuyers(() => jsonResponse(page([buyer({ name })])))
    renderPage()
    const expand = await screen.findByRole('button', { name: 'Показати повну назву' })
    expect(expand).toHaveAttribute('aria-expanded', 'false')
    await user.click(expand)
    expect(screen.getByRole('button', { name: 'Згорнути назву' })).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('link', { name })).toHaveAttribute('href', '/buyers/00000001')
    await user.click(screen.getByRole('button', { name: 'Повні назви' }))
    expect(screen.queryByRole('button', { name: 'Згорнути назву' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Повні назви' })).toHaveAttribute('aria-pressed', 'true')
    const explanation = screen.getByText(/кілька випадкових збігів/)
    expect(explanation).not.toBeVisible()
    await user.click(screen.getByText('Як формується черга'))
    expect(explanation).toBeVisible()
  })

  beforeEach(() => {
    vi.unstubAllGlobals()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('запитує ранжування скорованих і показує частку «Немає даних» при нульовому знаменнику', async () => {
    const fetchMock = stubBuyers(() =>
      jsonResponse(
        page([
          buyer(),
          buyer({
            id: '00000002',
            name: 'Синтетичний замовник Б',
            n_scored: 0,
            n_top_1pct: 0,
            top_share: null,
            smoothed_top_share: null,
            max_score: null,
          }),
        ]),
      ),
    )
    renderPage()

    const table = await screen.findByRole('table', { name: /замовники/i })
    const second = within(table).getByRole('row', {
      name: /Синтетичний замовник Б/,
    })
    // Частка з урахуванням обсягу пояснює брак закупівель, фактична частка й сума порожні.
    expect(within(second).getByText('Замало закупівель')).toBeInTheDocument()
    expect(within(second).getAllByText('Немає даних')).toHaveLength(2)
    const firstUrl = callUrl(fetchMock.mock.calls[0]?.[0] as RequestInfo | URL)
    expect(firstUrl.searchParams.get('population')).toBe('scored')
    expect(firstUrl.pathname).toBe('/api/v1/buyers')
  })

  it('перемикає сукупність запитом до сервера, а не пересортуванням рядків', async () => {
    const fetchMock = stubBuyers(() => jsonResponse(page([buyer()])))
    renderPage()
    await screen.findByRole('table', { name: /замовники/i })

    await userEvent.click(screen.getByRole('button', { name: 'Весь каталог' }))

    expect(screen.getByRole('button', { name: 'Весь каталог' })).toHaveAttribute('aria-pressed', 'true')
    await screen.findByRole('table', { name: /замовники/i })
    const urls = fetchMock.mock.calls.map(([input]) => callUrl(input))
    const last = urls.at(-1)
    expect(last?.searchParams.get('population')).toBe('catalog')
    // Сортування лишається серверним: клієнт не передає власного порядку.
    expect(urls.every((url) => !url.searchParams.has('sort'))).toBe(true)
  })

  it('показує порожній стан, коли за запитом немає замовників', async () => {
    stubBuyers(() => jsonResponse(page([])))
    renderPage('/buyers?q=невідомо')

    expect(await screen.findByText('Немає замовників за цим запитом')).toBeInTheDocument()
  })

  it('догружає наступну сторінку з курсором і закріпленим dataset_id', async () => {
    const fetchMock = stubBuyers((url) =>
      url.searchParams.get('cursor') === 'cursor-2'
        ? jsonResponse(page([buyer({ id: '00000003', name: 'Другий' })]))
        : jsonResponse(page([buyer()], { next_cursor: 'cursor-2', has_more: true })),
    )
    renderPage()
    await screen.findByRole('row', { name: /Синтетичний замовник А/ })

    await userEvent.click(screen.getByRole('button', { name: 'Показати ще' }))

    expect(await screen.findByRole('row', { name: /Другий/ })).toBeInTheDocument()
    const next = callUrl(fetchMock.mock.calls.at(-1)?.[0] as RequestInfo | URL)
    expect(next.searchParams.get('cursor')).toBe('cursor-2')
    expect(next.searchParams.get('dataset_id')).toBe(meta.dataset_id)
  })
  it('пошук запитує сервер після паузи, а не на кожен символ', async () => {
    const fetchMock = stubBuyers(() => jsonResponse(page([buyer()])))
    renderPage()
    await screen.findByRole('table', { name: /замовники/i })

    await userEvent.type(screen.getByRole('searchbox'), 'Іван')

    await vi.waitFor(() => {
      expect(queriesSent(fetchMock)).toContain('Іван')
    })
    expect(queriesSent(fetchMock)).not.toContain('І')
    expect(queriesSent(fetchMock)).not.toContain('Іва')
  })
  it('пошук з 422 пояснює зміну запиту без кнопки повтору', async () => {
    stubBuyers(() =>
      jsonResponse(
        {
          code: 'invalid_query',
          message: 'x',
          details: [],
          correlation_id: 'test',
        },
        422,
      ),
    )
    renderPage()

    expect(await screen.findByText('Змініть запит і спробуйте знову.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Спробувати знову' })).toBeNull()
  })

  it('ненульова частка менша за 0,01% не показується як нуль', async () => {
    stubBuyers(() => jsonResponse(page([buyer({ n_scored: 30000, n_top_1pct: 1, top_share: 0.0000333 })])))
    renderPage()

    expect(await screen.findByText('менше 0,01%')).toBeInTheDocument()
  })

  it('поле пошуку обмежене 200 символами, як сервер', async () => {
    stubBuyers(() => jsonResponse(page([buyer()])))
    renderPage()

    expect(await screen.findByRole('searchbox')).toHaveAttribute('maxLength', '200')
  })

  it('головною колонкою робить частку з урахуванням обсягу й пояснює її без жаргону', async () => {
    stubBuyers(() => jsonResponse(page([buyer()])))
    renderPage()

    const table = await screen.findByRole('table', { name: /замовники/i })
    const headers = within(table)
      .getAllByRole('columnheader')
      .map((header) => header.textContent)
    expect(headers[3]).toBe('Частка з урахуванням обсягу')
    expect(headers).not.toContain('Макс. бал')
    const row = within(table).getByRole('row', { name: /Синтетичний замовник А/ })
    expect(within(row).getByText('3,12%')).toBeInTheDocument()
    expect(within(row).getByText('10%')).toBeInTheDocument()
    expect(screen.getByText(/кілька випадкових збігів не піднімали/i)).toBeInTheDocument()
    expect(screen.queryByText(/поправк|згладжен|портфел/i)).not.toBeInTheDocument()
  })

  it('пояснює, що черга замовників не є рейтингом ризику', async () => {
    stubBuyers(() => jsonResponse(page([buyer()])))
    renderPage()

    expect(await screen.findByText(/а не рейтинг ризику/i)).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: /сума у верхньому\s1%/i })).toBeInTheDocument()
  })
})
