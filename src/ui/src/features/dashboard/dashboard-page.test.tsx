import { render, screen, within } from '@testing-library/react'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { failure, json, requestOf } from '@/test/api-stub'
import { DashboardPage } from './dashboard-page'

const complete = { observed: 100, eligible: 100, unit: 'procedures', status: 'complete', reason: null }
const meta = {
  dataset_id: 'dataset-1',
  model_id: 'model-1',
  model_artifact_sha256: 'a'.repeat(64),
  reference_id: 'reference-1',
  reference_n: 1000,
  period: { from: '2025-01-01', to: '2025-12-31', date_field: 'regime_date', timezone: 'Europe/Kyiv' },
  built_at: '2026-10-01T00:00:00Z',
  source_time: { observed_at: '2026-09-30T00:00:00Z', as_of: null, source: 'prozorro', unknown_reason: null },
  coverage: complete,
  demo: false,
}

function buyer(overrides: Record<string, unknown>) {
  return {
    id: '00000001',
    name: 'Синтетичний замовник',
    n_catalog: 40,
    n_scored: 20,
    n_top_1pct: 2,
    top_share: 0.1,
    smoothed_top_share: 0.0312,
    max_score: '0.912345678',
    top_amounts: [],
    ...overrides,
  }
}

const unstratifiedMeta = { ...meta, ranking: { stratified: false, score_revision: null, scored_share: 0.4 } }

const legacyTender = {
  id: '00000000000000000000000000000001',
  code: 'SYNTH-1',
  title: 'Синтетична закупівля',
  buyer: { id: '00012345', name: 'Синтетичний замовник' },
  regime_date: '2025-03-01',
  cpv: '09130',
  region: null,
  score: '0.612345678',
  score_unavailable_reason: null,
  tail_count: 10,
  tail_share: 0.01,
  top_1pct: false,
  reference_n: 1000,
  stratum: null,
  stratum_n: null,
  stratum_percentile: null,
  priority_band: null,
}

const dictionaryEntry = (value: string, label: string) => ({
  value,
  label,
  coverage: { observed: 1, eligible: 1, unit: 'dictionary_entries', status: 'complete', reason: null },
})

const filters = {
  dimensions: [
    { id: 'cpv', label: 'CPV', values: [dictionaryEntry('09130', 'Нафта і дистиляти')] },
    { id: 'region', label: 'Регіон', values: [dictionaryEntry('Одеська область', 'Одеська область')] },
  ],
  supported_filters: {},
  supported_sorts: {},
}

function stubApi(
  buyers: unknown[],
  { stratified = true, feed = [legacyTender] }: { stratified?: boolean; feed?: unknown[] } = {},
) {
  const publishedMeta = stratified ? meta : unstratifiedMeta
  const feedQueries: URLSearchParams[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(requestOf(input, init).url)
      if (url.pathname === '/api/v1/stats/overview') {
        return json({
          data: {
            n_catalog: 200,
            n_scored: 100,
            n_top_1pct: 5,
            amounts: [{ amount: '123456.00', currency: 'UAH' }],
            money_coverage: complete,
            exclusions: [],
          },
          meta: publishedMeta,
        })
      }
      if (url.pathname === '/api/v1/buyers') {
        return json({ items: buyers, next_cursor: null, has_more: false, dataset_id: 'dataset-1', meta })
      }
      if (url.pathname === '/api/v1/tenders') {
        feedQueries.push(url.searchParams)
        // Без груп схожих закупівель порядок за позицією давав би порожню видачу.
        const items = !stratified && url.searchParams.get('sort') !== 'percentile_desc' ? feed : []
        return json({ items, next_cursor: null, has_more: false, dataset_id: 'dataset-1', meta: publishedMeta })
      }
      if (url.pathname === '/api/v1/filters') return json({ data: filters, meta })
      return json({ code: 'unexpected', message: '', details: [], correlation_id: 'test' }, 500)
    }),
  )
  return feedQueries
}

function renderPage() {
  render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('огляд', () => {
  it('розрізняє відсутню публікацію й недоступне сховище за кодом 503', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => failure('dataset_unavailable', 503)),
    )
    const { unmount } = render(
      <QueryClientProvider client={createQueryClient()}>
        <MemoryRouter>
          <DashboardPage />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(await screen.findByText('Дані ще не опубліковано')).toBeVisible()
    unmount()

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => failure('database_unavailable', 503)),
    )
    renderPage()
    expect(await screen.findByText('Сховище тимчасово недоступне')).toBeVisible()
    expect(screen.queryByText('Дані ще не опубліковано')).toBeNull()
  })

  it('рахує верхній 1% серед схожих за сумою і бере стрічку за позицією в групі', async () => {
    const feedQueries = stubApi([])
    renderPage()

    expect(await screen.findByText('Верхній 1% серед схожих за сумою')).toBeVisible()
    expect(screen.getByText(/окремо в кожній групі схожих за сумою закупівель/)).toBeVisible()
    await screen.findByText('Оцінених процедур поки немає')
    expect(feedQueries[0]?.get('sort')).toBe('percentile_desc')
    expect(feedQueries[0]?.get('limit')).toBe('10')
  })

  it('замовників показує кількістю у верхньому 1% і часткою з урахуванням обсягу, а не найвищим балом', async () => {
    stubApi([buyer({}), buyer({ id: '00000002', name: 'Замовник без частки', smoothed_top_share: null })])
    renderPage()

    expect(await screen.findByText('3,12%')).toBeVisible()
    expect(screen.getByText('замало закупівель')).toBeVisible()
    expect(screen.getAllByText('2 з 20 оцінених закупівель у верхньому 1%')).toHaveLength(2)
    expect(screen.queryByText(/поправк|згладжен/i)).toBeNull()
    expect(screen.queryByText(/Найвищий бал/)).toBeNull()
  })

  it('без груп схожих закупівель не просить порядок за позицією, і блок процедур не порожній', async () => {
    const feedQueries = stubApi([], { stratified: false })
    renderPage()

    expect(await screen.findByText('Синтетична закупівля')).toBeVisible()
    expect(feedQueries.some((query) => query.get('sort') === 'percentile_desc')).toBe(false)
    expect(feedQueries[0]?.get('sort')).toBe('score_desc')
    expect(screen.getByText(/найвищим внутрішнім балом моделі/)).toBeVisible()
    expect(screen.queryByText(/Група пріоритету не визначена/)).toBeNull()
    expect(screen.getByText(/Верхні 1%/)).toBeVisible()
  })

  it('без назви в даних заголовком стає код закупівлі, а назва CPV і регіон ідуть у підрядок', async () => {
    stubApi([], {
      stratified: false,
      feed: [
        { ...legacyTender, title: null, region: 'Одеська область' },
        { ...legacyTender, id: '00000000000000000000000000000002', code: 'SYNTH-2', title: null, region: '0000000' },
      ],
    })
    renderPage()

    expect(await screen.findByRole('link', { name: 'SYNTH-1' })).toBeVisible()
    expect(screen.getByRole('link', { name: 'SYNTH-2' })).toBeVisible()
    expect(screen.queryByRole('link', { name: 'Нафта і дистиляти' })).toBeNull()
    expect(screen.getAllByText(/Нафта і дистиляти/)).toHaveLength(2)
    expect(screen.getByText(/Нафта і дистиляти · 01\.03\.2025 · Одеська область/)).toBeVisible()
    expect(screen.queryByText(/0000000/)).toBeNull()
  })

  it('замовники й мої перевірки стоять окремими розділами з власними заголовками', async () => {
    stubApi([buyer({})])
    renderPage()

    const buyersSection = await screen.findByRole('region', { name: 'Замовники для перевірки' })
    const ownSection = screen.getByRole('region', { name: 'Мої перевірки' })
    expect(buyersSection).not.toContainElement(ownSection)
    expect(within(buyersSection).getByRole('link', { name: /Усі замовники/ })).toHaveAttribute('href', '/buyers')
    expect(within(ownSection).getByRole('link', { name: 'Відкрити мої перевірки' })).toHaveAttribute('href', '/cases')
    expect(within(buyersSection).queryByText(/випадкових збігів/)).toBeNull()
  })
})
