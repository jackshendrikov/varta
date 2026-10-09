import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery } from '@/features/auth/session'
import { createQueryClient } from '@/lib/query'
import { OWNER, failure, json, requestOf } from '@/test/api-stub'
import { TendersPage } from './tenders-page'

const UNSTRATIFIED_META = {
  dataset_id: 'd1',
  model_id: 'model-1',
  model_artifact_sha256: 'a'.repeat(64),
  reference_id: 'reference-1',
  reference_n: 1000,
  period: { from: '2025-01-01', to: '2025-12-31', date_field: 'regime_date', timezone: 'Europe/Kyiv' },
  built_at: '2026-10-01T00:00:00Z',
  source_time: { observed_at: '2026-09-30T00:00:00Z', as_of: null, source: 'prozorro', unknown_reason: null },
  coverage: { observed: 1, eligible: 1, unit: 'procedures', status: 'complete', reason: null },
  demo: false,
  ranking: { stratified: false, score_revision: null, scored_share: 0.4 },
}

async function firstQuery(queries: URLSearchParams[]) {
  await waitFor(() => expect(queries.length).toBeGreaterThan(0))
}

function feedItem() {
  return {
    id: '00000000000000000000000000000001',
    code: 'SYNTH-1',
    title: 'Синтетична закупівля',
    buyer: { id: '00012345', name: 'Синтетичний замовник' },
    regime_date: '2025-03-01',
    cpv: '09130',
    region: null,
    category: 'goods',
    segment: 'A',
    disclosure: 'mandatory',
    enriched: true,
    procurement_method_type: 'reporting',
    tender_value: { amount: '75000.00', currency: 'UAH' },
    reference_n: 1000,
    score: '0.612345678',
    score_unavailable_reason: null,
    tail_count: 10,
    tail_share: 0.01,
    top_1pct: false,
    stratum: null,
    stratum_n: null,
    stratum_percentile: null,
    priority_band: null,
    subject_signals: null,
  }
}

function stubApi(options: { stratified?: boolean; feedFailure?: { status: number; code: string } } = {}) {
  const feedQueries: URLSearchParams[] = []
  const stratified = options.stratified ?? true
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(requestOf(input, init).url)
      if (url.pathname === '/api/v1/tenders') {
        feedQueries.push(url.searchParams)
        if (options.feedFailure) return failure(options.feedFailure.code, options.feedFailure.status)
        if (stratified) {
          return json({ items: [], next_cursor: null, has_more: false, dataset_id: 'd1', meta: null })
        }
        // Публікація без страт: процентильний порядок давав би порожню стрічку.
        const requested = url.searchParams.get('sort')
        return json({
          items: requested === 'percentile_desc' ? [] : [feedItem()],
          next_cursor: null,
          has_more: false,
          dataset_id: 'd1',
          meta: UNSTRATIFIED_META,
          sort_applied: requested,
        })
      }
      if (url.pathname === '/api/v1/meta/dataset') {
        return json({ data: {}, meta: stratified ? null : UNSTRATIFIED_META })
      }
      return json({ data: { dimensions: [], supported_filters: {}, supported_sorts: {} }, meta: null })
    }),
  )
  return feedQueries
}

function renderPage(path = '/tenders') {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <TendersPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('стрічка процедур: порядок і розподіл за замовниками', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('типово сортує за процентилем і обмежує кількість процедур від замовника', async () => {
    const queries = stubApi()
    renderPage()

    expect(await screen.findByRole('checkbox', { name: /Обмежити кількість процедур/ })).toBeChecked()
    await firstQuery(queries)
    expect(screen.getByRole('combobox', { name: 'Найбільше процедур від одного замовника' })).toHaveTextContent('3')
    expect(queries[0]?.get('sort')).toBe('percentile_desc')
    expect(queries[0]?.get('diversify')).toBe('buyer')
    expect(queries[0]?.has('per_buyer')).toBe(false)
  })

  it('передає обрану кількість і порядок за внутрішнім балом', async () => {
    const queries = stubApi()
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('combobox', { name: 'Найбільше процедур від одного замовника' }))
    await user.click(screen.getByRole('option', { name: '2' }))
    await user.click(screen.getByRole('combobox', { name: 'Порядок процедур' }))
    await user.click(screen.getByRole('option', { name: 'За внутрішнім балом моделі' }))

    const last = queries.at(-1)
    expect(last?.get('per_buyer')).toBe('2')
    expect(last?.get('sort')).toBe('score_desc')
    expect(last?.get('diversify')).toBe('buyer')
  }, 15_000)

  it('вимкнення обмеження ховає вибір кількості й надсилає diversify=none', async () => {
    const queries = stubApi()
    const user = userEvent.setup()
    renderPage('/tenders?per_buyer=2')

    await user.click(await screen.findByRole('checkbox', { name: /Обмежити кількість процедур/ }))

    expect(screen.queryByRole('combobox', { name: 'Найбільше процедур від одного замовника' })).toBeNull()
    expect(queries.at(-1)?.get('diversify')).toBe('none')
    expect(queries.at(-1)?.has('per_buyer')).toBe(false)
  })

  it('у каталозі немає ні груп, ні порядку, ні обмеження за замовником', async () => {
    const queries = stubApi()
    renderPage('/tenders?population=catalog&priority_band=A&per_buyer=2')

    await screen.findByRole('button', { name: 'Усі завершені, у гривнях' })
    await firstQuery(queries)
    expect(screen.queryByRole('checkbox', { name: /Обмежити кількість процедур/ })).toBeNull()
    expect(screen.queryByRole('combobox', { name: 'Порядок процедур' })).toBeNull()
    expect(queries[0]?.get('sort')).toBe('date_desc')
    expect(queries[0]?.get('diversify')).toBe('none')
    expect(queries[0]?.has('priority_band')).toBe(false)
    expect(queries[0]?.has('per_buyer')).toBe(false)
  })

  it('фільтр групи пріоритету йде в запит', async () => {
    const queries = stubApi()
    renderPage('/tenders?priority_band=C')

    await screen.findByRole('combobox', { name: 'Група пріоритету' })
    await firstQuery(queries)
    expect(queries[0]?.get('priority_band')).toBe('C')
  })

  it('без страт у публікації стрічка не порожня: порядок за балом, без групи пріоритету', async () => {
    const queries = stubApi({ stratified: false })
    renderPage('/tenders?priority_band=A')

    expect(await screen.findByText(/Показано 1 процедур/)).toBeVisible()
    expect(queries.some((query) => query.get('sort') === 'percentile_desc')).toBe(false)
    expect(queries.every((query) => !query.has('priority_band'))).toBe(true)
    expect(screen.queryByRole('combobox', { name: 'Група пріоритету' })).toBeNull()
    expect(screen.queryByRole('combobox', { name: 'Порядок процедур' })).toBeNull()
  })

  it('без страт пояснює, що порядок йде за внутрішнім балом', async () => {
    stubApi({ stratified: false })
    renderPage()

    expect(
      await screen.findByText(
        'Порядок: за внутрішнім балом (позиція в групі схожих закупівель недоступна в цій публікації)',
      ),
    ).toBeVisible()
  })

  it('зі стратами не показує рядка про порядок за балом', async () => {
    stubApi()
    renderPage()

    await screen.findByRole('combobox', { name: 'Порядок процедур' })
    expect(screen.queryByText(/позиція в групі схожих закупівель недоступна/)).toBeNull()
  })
})

describe('стрічка процедур: вивантаження CSV', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('кнопка неактивна, поки стрічка порожня', async () => {
    stubApi()
    renderPage()

    await screen.findByText('За цими умовами процедур немає')
    expect(screen.getByRole('button', { name: 'Завантажити CSV' })).toBeDisabled()
  })

  it('кнопка стає активною, коли є результати', async () => {
    stubApi({ stratified: false })
    renderPage()

    expect(await screen.findByText(/Показано 1 процедур/)).toBeVisible()
    expect(screen.getByRole('button', { name: 'Завантажити CSV' })).toBeEnabled()
  })
})

describe('стрічка процедур: відмова сервера 503', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('503 dataset_unavailable показує, що дані ще не опубліковано', async () => {
    stubApi({ feedFailure: { status: 503, code: 'dataset_unavailable' } })
    renderPage()

    expect(await screen.findByText('Дані ще не опубліковано')).toBeVisible()
    expect(screen.queryByText(/Сховище тимчасово недоступне/)).toBeNull()
  })

  it('503 database_unavailable не видає тимчасову відмову за відсутність даних і дає повторити', async () => {
    const queries = stubApi({ feedFailure: { status: 503, code: 'database_unavailable' } })
    const user = userEvent.setup()
    renderPage()

    expect(await screen.findByText(/Сховище тимчасово недоступне/)).toBeVisible()
    expect(screen.queryByText('Дані ще не опубліковано')).toBeNull()
    const before = queries.length
    await user.click(screen.getByRole('button', { name: 'Спробувати знову' }))
    await waitFor(() => expect(queries.length).toBeGreaterThan(before))
  })
})
