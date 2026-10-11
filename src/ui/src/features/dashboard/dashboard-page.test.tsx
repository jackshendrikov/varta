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

const watchlistSummary = {
  watchlist: { dataset_id: 'dataset-1', watchlist_id: 'watchlist-1', rules_version: 'rules_v1' },
  levels: [
    { level: 1, level_label: 'I-1', count: 1234, share: 0.01 },
    { level: 2, level_label: 'I-2', count: 5678, share: 0.05 },
    { level: 3, level_label: 'I-3', count: 90, share: 0.001 },
  ],
  rules: [],
  coverage: {
    candidates: 120000,
    queue_rows: 7002,
    default_list_rows: 5000,
    buyers: 800,
    without_features_row: 0,
    without_value: 0,
    i1_without_series: 0,
    funnel: {},
  },
}

function stubApi(
  buyers: unknown[],
  {
    stratified = true,
    feed = [legacyTender],
    watchlist = () => json({ data: watchlistSummary, meta }),
  }: { stratified?: boolean; feed?: unknown[]; watchlist?: () => Response } = {},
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
      if (url.pathname === '/api/v1/watchlist/summary') {
        expect(url.searchParams.get('dataset_id')).toBe('dataset-1')
        return watchlist()
      }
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

  it('підписує період дослідження з 19.10.2022 по 31.12.2025, а не межі каталогу', async () => {
    stubApi([])
    renderPage()

    expect(await screen.findByText(/Період дослідження: з 19\.10\.2022 по 31\.12\.2025/)).toBeVisible()
    expect(screen.queryByText(/2017|01\.01\.2025/)).toBeNull()
  })

  it('картка черги показує процедури поза моделлю за рівнями й веде до черги', async () => {
    stubApi([])
    renderPage()

    const card = await screen.findByRole('region', { name: 'Черга за індикаторами' })
    expect(await within(card).findByText('1 234')).toBeVisible()
    expect(within(card).getByText('5 678')).toBeVisible()
    expect(within(card).getByText('90')).toBeVisible()
    expect(within(card).getByText('Рівень I-1')).toBeVisible()
    expect(within(card).getByText(/у типовий список не входить/)).toBeVisible()
    expect(within(card).getByText(/до 120\s000 процедур поза моделлю/)).toBeVisible()
    expect(within(card).getByText(/Правило не доводить порушення/)).toBeVisible()
    expect(within(card).getByRole('link', { name: /Відкрити чергу/ })).toHaveAttribute('href', '/watchlist')
    expect(card.textContent).not.toMatch(/ймовірн|\d\s%/)
  })

  it('картка черги без публікації пише «ще не опубліковано», а не про збій, і огляд працює', async () => {
    stubApi([], { watchlist: () => failure('watchlist_unavailable', 503) })
    renderPage()

    const card = await screen.findByRole('region', { name: 'Черга за індикаторами' })
    expect(await within(card).findByText(/Дані ще не опубліковано/)).toBeVisible()
    expect(within(card).queryByText(/Не вдалося завантажити/)).toBeNull()
    expect(screen.getByText('Завершені процедури')).toBeVisible()
  })

  it('картка черги при збої пропонує повтор', async () => {
    stubApi([], { watchlist: () => failure('internal_error', 500) })
    renderPage()

    const card = await screen.findByRole('region', { name: 'Черга за індикаторами' })
    expect(await within(card).findByRole('button', { name: 'Спробувати знову' })).toBeVisible()
  })
})
