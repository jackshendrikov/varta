import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { failure, requestOf } from '@/test/api-stub'
import { defaultTenderFilters, toTenderQuery, type TenderFilters } from './filters'
import { TenderExportControl } from './tender-export-control'
import { exportFilename, toExportQuery } from './export-csv'

const filters: TenderFilters = {
  ...defaultTenderFilters,
  population: 'scored',
  cpv: '09130',
  dateFrom: '2024-01-01',
  diversify: true,
  perBuyer: '5',
}

describe('запит і назва файлу вивантаження', () => {
  it('бере ті самі фільтри, що й стрічка, без сторінкових параметрів', () => {
    const feed = toTenderQuery(filters, { cursor: 'abc', datasetId: 'd1' }, true)
    const query = toExportQuery(filters, 'd1', true)

    expect(query).not.toHaveProperty('limit')
    expect(query).not.toHaveProperty('cursor')
    expect(query).toEqual({ ...feed, limit: undefined, cursor: undefined })
    expect(query.dataset_id).toBe('d1')
    expect(query.cpv).toBe('09130')
    expect(query.per_buyer).toBe(5)
  })

  it('називає файл за локальною датою', () => {
    expect(exportFilename(new Date(2026, 9, 9, 23, 59))).toBe('varta-procedures-2026-10-09.csv')
    expect(exportFilename(new Date(2026, 0, 3))).toBe('varta-procedures-2026-01-03.csv')
  })
})

function renderControl(props: Partial<React.ComponentProps<typeof TenderExportControl>> = {}) {
  return render(
    <QueryClientProvider client={createQueryClient()}>
      <TenderExportControl filters={filters} stratified datasetId="d1" disabled={false} {...props} />
    </QueryClientProvider>,
  )
}

function csvResponse(headers: Record<string, string> = {}) {
  return new Response('﻿Код процедури\r\n', {
    status: 200,
    headers: { 'Content-Type': 'text/csv; charset=utf-8', ...headers },
  })
}

describe('кнопка вивантаження CSV', () => {
  let requests: Request[]
  let saved: { href: string; download: string }[]

  beforeEach(() => {
    requests = []
    saved = []
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:csv'), revokeObjectURL: vi.fn() }))
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      saved.push({ href: this.href, download: this.download })
    })
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  function stubFetch(respond: (request: Request) => Response | Promise<Response>) {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const request = requestOf(input, init)
        requests.push(request)
        return respond(request)
      }),
    )
  }

  it('описує ліміт у підказці, доступній і з клавіатури, а не постійним текстом', async () => {
    renderControl()

    const button = screen.getByRole('button', { name: 'Завантажити CSV' })
    const tip = screen.getByRole('tooltip')
    expect(button).toBeEnabled()
    expect(button).toHaveAttribute('aria-describedby', tip.id)
    expect(tip).toHaveTextContent(/До 50[\s\u00a0\u202f]000 рядків за поточними фільтрами/)
    expect(tip).toHaveClass('invisible', 'group-focus-within:visible', 'group-hover:visible')
    expect(button.querySelector('svg')).toHaveAttribute('aria-hidden', 'true')
  })

  it('підказка кнопки закривається за Escape без додаткової інформаційної кнопки', async () => {
    renderControl()
    expect(screen.queryByRole('button', { name: 'Про вивантаження' })).toBeNull()
    await userEvent.tab()
    expect(screen.getByRole('button', { name: 'Завантажити CSV' })).toHaveFocus()
    expect(screen.getByRole('tooltip')).toHaveClass('group-focus-within:visible')
    await userEvent.keyboard('{Escape}')
    expect(screen.getByRole('tooltip')).toHaveClass('invisible')
    expect(screen.getByRole('tooltip')).not.toHaveClass('group-focus-within:visible', 'group-hover:visible')
  })

  it('не вмикається, поки немає результатів', () => {
    renderControl({ disabled: true })

    expect(screen.getByRole('button', { name: 'Завантажити CSV' })).toBeDisabled()
  })

  it('завантажує файл із тими самими параметрами, що й стрічка, і повідомляє про успіх', async () => {
    stubFetch(() => csvResponse())
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    await waitFor(() => expect(saved).toHaveLength(1))
    const url = new URL(requests[0]!.url)
    expect(url.pathname).toBe('/api/v1/tenders/export')
    expect(requests[0]!.method).toBe('GET')
    expect(requests[0]!.credentials).toBe('same-origin')
    expect(url.searchParams.get('cpv')).toBe('09130')
    expect(url.searchParams.get('date_from')).toBe('2024-01-01')
    expect(url.searchParams.get('dataset_id')).toBe('d1')
    expect(url.searchParams.get('per_buyer')).toBe('5')
    expect(url.searchParams.has('limit')).toBe(false)
    expect(url.searchParams.has('cursor')).toBe(false)
    expect(saved[0]!.download).toMatch(/^varta-procedures-\d{4}-\d{2}-\d{2}\.csv$/)
    expect(await screen.findByText('Файл збережено.')).toBeInTheDocument()
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:csv')
  })

  it('попереджає, що обмеження за замовником у файлі не застосовано', async () => {
    stubFetch(() => csvResponse({ 'X-Export-Per-Buyer-Dropped': 'true' }))
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByText(/обмеження за замовником у файлі не застосовано/i)).toBeInTheDocument()
  })

  it.each([
    ['Експорт усічено: показано перші 50000 процедур, інші відкинуто.', /Файл усічено до 50[\s\u00a0\u202f]000 рядків/],
    [
      'Експорт неповний: за ліміт часу 120 с вивантажено 700 процедур.',
      /Файл неповний: вивантаження зупинено за ліміт часу/,
    ],
  ])('після реального експорту повідомляє про неповний файл: %s', async (note, message) => {
    const body = '\ufeffКод процедури\r\nUA-1\r\n' + note + '\r\n'
    stubFetch(() => new Response(body, { status: 200, headers: { 'Content-Type': 'text/csv' } }))
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByText(message)).toBeInTheDocument()
    expect(saved).toHaveLength(1)
  })

  it('повний файл не супроводжується попередженням про неповноту', async () => {
    stubFetch(() => csvResponse())
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByText('Файл збережено.')).toBeInTheDocument()
    expect(screen.queryByText(/Файл усічено|Файл неповний/)).toBeNull()
  })

  it('під час підготовки блокує повторний клік', async () => {
    let finish: (response: Response) => void = () => undefined
    stubFetch(() => new Promise<Response>((resolve) => (finish = resolve)))
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    const busy = await screen.findByRole('button', { name: 'Готуємо файл…' })
    expect(busy).toBeDisabled()
    finish(csvResponse())
    await waitFor(() => expect(saved).toHaveLength(1))
    expect(requests).toHaveLength(1)
  })

  it('на 429 показує, через скільки секунд повторити, і не зберігає файл', async () => {
    stubFetch(() => {
      const response = failure('rate_limited', 429)
      return new Response(response.body, {
        status: 429,
        headers: { 'Content-Type': 'application/json', 'Retry-After': '7' },
      })
    })
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Забагато вивантажень. Спробуйте через 7 с.')
    expect(saved).toHaveLength(0)
    expect(screen.getByRole('button', { name: 'Завантажити CSV' })).toBeEnabled()
  })

  it('на 503 радить звузити фільтри', async () => {
    stubFetch(() => failure('database_unavailable', 503))
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Вивантаження зараз недоступне')
    expect(screen.getByRole('alert')).toHaveTextContent('Звузьте фільтри')
    expect(saved).toHaveLength(0)
  })

  it('на 409 просить оновити стрічку', async () => {
    stubFetch(() => failure('dataset_changed', 409))
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Дані оновилися')
  })

  it('на обрив потоку не зберігає частковий файл', async () => {
    stubFetch(() => {
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode('Код процедури\r\n'))
          controller.error(new TypeError('network error'))
        },
      })
      return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/csv' } })
    })
    renderControl()

    await userEvent.click(screen.getByRole('button', { name: 'Завантажити CSV' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Вивантаження перервано')
    expect(saved).toHaveLength(0)
  })
})
