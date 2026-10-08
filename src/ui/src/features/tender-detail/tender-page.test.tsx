import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery } from '@/features/auth/session'
import { createQueryClient } from '@/lib/query'
import { OWNER, makeCase } from '@/test/api-stub'
import { TenderPage } from './tender-page'

const TENDER_ID = '00000000000000000000000000000001'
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

const coverage = meta.coverage

function detail(overrides: Record<string, unknown> = {}) {
  return {
    id: TENDER_ID,
    code: 'SYNTH-1',
    title: 'Синтетична закупівля',
    buyer: { id: '00012345', name: 'Синтетичний замовник' },
    regime_date: '2024-03-01',
    cpv: '09130',
    region: null,
    category: 'goods',
    segment: 'A',
    disclosure: 'mandatory',
    enriched: true,
    procurement_method_type: 'reporting',
    tender_value: { amount: '100000.00', currency: 'UAH' },
    award_value: null,
    prozorro_url: null,
    published_at: null,
    reference_n: 1000,
    score: '0.377540669',
    score_unavailable_reason: null,
    tail_count: 3,
    tail_share: 0.003,
    top_1pct: true,
    threshold: {
      rule_version: 'thresholds-v1',
      unavailable_reason: null,
      value: { amount: '200000.00', currency: 'UAH' },
    },
    signals: [],
    coverage,
    source_time: meta.source_time,
    ...overrides,
  }
}

const explanation = {
  explanation: {
    model_id: 'additive_context_audit_history',
    explanation_space: 'log_odds',
    base_value: -1,
    raw_score: -0.5,
    output_link: 'sigmoid',
    model_artifact_sha256: sha,
    score: '0.377540669',
    contributions: [
      {
        feature: 'amount',
        label: 'Сума процедури',
        contribution: 0.7,
        model_value: 1.2,
        observed: true,
        raw_value: '100000.00',
        raw_unavailable_reason: null,
      },
      {
        feature: 'region',
        label: 'Регіон',
        contribution: -0.2,
        model_value: null,
        observed: false,
        raw_value: null,
        raw_unavailable_reason: 'Сире значення не збережено',
      },
    ],
  },
  unavailable_reason: null,
}

const monitorings = {
  items: [
    {
      id: 'm-before',
      tender_id: TENDER_ID,
      scope: 'buyer_history',
      status: 'completed',
      raw_status: 'completed',
      focal_date: '2024-03-01',
      temporal_relation: 'before_focal',
      available_to_model: true,
      conclusion: { violation_occurred: false, violation_types: [] },
      conclusion_published_at: '2024-01-15T00:00:00Z',
      modified_at: null,
      observed_at: null,
      coverage,
    },
    {
      id: 'm-after',
      tender_id: TENDER_ID,
      scope: 'tender',
      status: 'active',
      raw_status: 'active',
      focal_date: '2024-03-01',
      temporal_relation: 'on_or_after_focal',
      available_to_model: false,
      conclusion: null,
      conclusion_published_at: null,
      modified_at: null,
      observed_at: null,
      coverage,
    },
  ],
  dataset_id: 'dataset-1',
  has_more: false,
  next_cursor: null,
  meta,
}

const related = {
  items: [],
  dataset_id: 'dataset-1',
  has_more: false,
  next_cursor: null,
  meta,
}

// Власні перевірки користувача для процедури; за замовчуванням порожньо.
let ownCases: unknown[] = []

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

// Заглушка API: відповіді залежать від шляху, а виклики фіксуються для перевірок.
function stubApi(
  tender: unknown,
  status = 200,
  explanationBody: unknown = explanation,
  monitoringPage: (url: URL) => Response | null = () => null,
) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(input instanceof Request ? input.url : String(input), 'http://localhost')
    if (url.pathname === `/api/v1/tenders/${TENDER_ID}`) {
      return status === 200
        ? jsonResponse({ data: tender, meta })
        : jsonResponse(
            {
              code: 'not_found',
              message: 'Не знайдено',
              details: [],
              correlation_id: 'test',
            },
            status,
          )
    }
    if (url.pathname === `/api/v1/tenders/${TENDER_ID}/explanation`) {
      return jsonResponse({ data: explanationBody, meta })
    }
    // Сервер віддає лише один scope за запит, тож фільтруємо так само.
    if (url.pathname === `/api/v1/tenders/${TENDER_ID}/monitorings`) {
      const page = monitoringPage(url)
      if (page) return page
      const scope = url.searchParams.get('scope')
      return jsonResponse({
        ...monitorings,
        items: monitorings.items.filter((item) => item.scope === scope),
      })
    }
    if (url.pathname === `/api/v1/tenders/${TENDER_ID}/related`) {
      return jsonResponse(related)
    }
    // Особиста перевірка для процедури: у цих тестах її ще не розпочато.
    if (url.pathname === '/api/v1/cases') {
      return jsonResponse({ items: ownCases, next_cursor: null, has_more: false })
    }
    return jsonResponse({ code: 'unexpected', message: '', details: [], correlation_id: 'test' }, 500)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage() {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[`/tenders/${TENDER_ID}`]}>
        <Routes>
          <Route path="/tenders/:id" element={<TenderPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('картка процедури', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    ownCases = []
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('показує внески з обома знаками, пропуски та таблицю без sigmoid для кожного внеску', async () => {
    stubApi(detail())
    renderPage()

    const table = await screen.findByRole('table', { name: /внески/i })
    const amountRow = within(table).getByRole('row', { name: /Сума процедури/ })
    const regionRow = within(table).getByRole('row', { name: /Регіон/ })

    expect(within(amountRow).getByText('+0,700')).toBeInTheDocument()
    expect(within(regionRow).getByText('−0,200')).toBeInTheDocument()
    expect(within(regionRow).getByText('Підставлено моделлю (імпутовано)')).toBeInTheDocument()
    expect(within(regionRow).getByText('Сире значення не збережено')).toBeInTheDocument()
  })

  it('попереджає, якщо внески не відтворюють бал', async () => {
    stubApi(detail(), 200, {
      ...explanation,
      explanation: { ...explanation.explanation, score: '0.500000000' },
    })
    renderPage()

    expect(await screen.findByRole('alert', { name: /пояснення/i })).toHaveTextContent('не відтворює бал')
    // Внески при розбіжності не показуються як причини.
    expect(screen.queryByRole('table', { name: /внески/i })).toBeNull()
  })

  it('не запитує пояснення для нескорованої процедури і називає причину', async () => {
    const fetchMock = stubApi(detail({ score: null, score_unavailable_reason: 'insufficient_inputs' }))
    renderPage()

    expect(await screen.findByText('Недостатньо вхідних даних для оцінки')).toBeInTheDocument()
    // Секції після картки мають дозавантажитися, перш ніж рахувати запити пояснення.
    await screen.findByText('Пов’язаних процедур не знайдено.')
    const explanationCalls = fetchMock.mock.calls.filter(([input]) =>
      String(input instanceof Request ? input.url : input).includes('/explanation'),
    )
    expect(explanationCalls).toHaveLength(0)
  })

  it('показує групу, процентиль у страті й сирий бал дрібно та не як ймовірність', async () => {
    stubApi(
      detail({
        stratum: 'A:50k_100k',
        stratum_n: 1200,
        stratum_percentile: 0.874,
        priority_band: 'A',
        subject_signals: {
          threshold_band: true,
          series_sum_crosses_threshold: null,
          buyer_hhi_window: 0.25,
          top_supplier_share_window: null,
          pair_first_time: false,
        },
      }),
    )
    renderPage()

    expect(await screen.findByText('Пріоритет A')).toBeInTheDocument()
    expect(screen.getByText('87-й із 100')).toBeInTheDocument()
    const raw = screen.getByText(/Внутрішнє значення моделі/)
    expect(raw).toHaveTextContent('0,378')
    expect(raw).toHaveTextContent('не ймовірність')
    expect(screen.queryByText(/\/ 1$/)).toBeNull()
    const signals = screen.getByRole('heading', { name: 'Предметні сигнали' }).parentElement as HTMLElement
    expect(within(signals).getByText('У смузі біля порога')).toBeInTheDocument()
    expect(within(signals).getByText('0,25')).toBeInTheDocument()
    // Відсутні сигнали не маскуються під нуль або «Ні».
    expect(within(signals).getAllByText('Немає даних')).toHaveLength(2)
  })

  it('для процедури поза областю моделі показує пояснення й лише предметні сигнали', async () => {
    const fetchMock = stubApi(
      detail({
        score: null,
        score_unavailable_reason: 'outside_model_support',
        tail_count: null,
        tail_share: null,
        top_1pct: null,
        disclosure: 'voluntary',
        subject_signals: {
          threshold_band: false,
          series_sum_crosses_threshold: true,
          buyer_hhi_window: null,
          top_supplier_share_window: 0.6,
          pair_first_time: null,
        },
      }),
    )
    renderPage()

    expect(await screen.findByText('Поза областю застосування моделі')).toBeInTheDocument()
    expect(screen.getByText(/Розкриття добровільне або сума поза діапазоном навчання/)).toBeInTheDocument()
    expect(screen.getByText(/Модельного бала для цієї процедури немає/)).toBeInTheDocument()
    expect(screen.getByText('Так')).toBeInTheDocument()
    expect(screen.getByText('60%')).toBeInTheDocument()
    expect(screen.getByText(/Модель до цієї процедури не застосовується/)).toBeInTheDocument()
    expect(screen.queryByText(/Процентиль/)).toBeNull()
    await screen.findByText('Пов’язаних процедур не знайдено.')
    const explanationCalls = fetchMock.mock.calls.filter(([input]) =>
      String(input instanceof Request ? input.url : input).includes('/explanation'),
    )
    expect(explanationCalls).toHaveLength(0)
  })

  it('без обʼєкта предметних сигналів і без групи не вигадує значень', async () => {
    stubApi(detail({ subject_signals: null, priority_band: null, stratum_percentile: null }))
    renderPage()

    expect(await screen.findByText('Група пріоритету не визначена')).toBeInTheDocument()
    expect(screen.getByText(/сигналів для цієї процедури в даних немає/)).toBeInTheDocument()
    expect(screen.queryByText(/Процентиль/)).toBeNull()
  })

  it('показує повідомлення, коли процедури немає в поточних даних', async () => {
    stubApi(null, 404)
    renderPage()

    expect(await screen.findByText('Процедуру не знайдено в поточних даних.')).toBeInTheDocument()
  })

  it('розділяє моніторинги до і після дати процедури', async () => {
    stubApi(detail())
    renderPage()

    const before = await screen.findByRole('region', {
      name: /до дати процедури/i,
    })
    const after = screen.getByRole('region', { name: /після дати процедури/i })

    expect(within(before).getByText('Завершено')).toBeInTheDocument()
    expect(within(after).getByText('Активний')).toBeInTheDocument()
    expect(within(after).getByText(/не доступний моделі/i)).toBeInTheDocument()
  })

  it(
    'дозавантажує лише незавершений scope із закріпленим dataset і переносить фокус ' + 'після останньої сторінки',
    async () => {
      const user = userEvent.setup()
      const fetchMock = stubApi(detail(), 200, explanation, (url) => {
        if (url.searchParams.get('scope') !== 'tender') return null
        const last = url.searchParams.has('cursor')
        return jsonResponse({
          ...monitorings,
          items: [
            { ...monitorings.items[1], id: last ? 'last' : 'first', raw_status: last ? 'last-page' : 'first-page' },
          ],
          has_more: !last,
          next_cursor: last ? null : 'next-tender',
        })
      })
      renderPage()
      await user.click(await screen.findByRole('button', { name: 'Показати ще' }))
      expect(await screen.findByText('у джерелі: last-page')).toBeInTheDocument()
      expect(screen.getByText('у джерелі: first-page')).toBeInTheDocument()
      expect(screen.getAllByRole('status').find((node) => node.textContent === 'Усі записи показано.')).toHaveFocus()
      const calls = fetchMock.mock.calls.map(
        ([input]) => new URL(input instanceof Request ? input.url : String(input), 'http://localhost'),
      )
      const next = calls.find((url) => url.searchParams.get('cursor') === 'next-tender')
      expect(next?.searchParams.get('dataset_id')).toBe('dataset-1')
      expect(calls.filter((url) => url.searchParams.get('scope') === 'buyer_history')).toHaveLength(1)
    },
  )

  it('зберігає успішний scope, якщо історія замовника недоступна', async () => {
    stubApi(detail(), 200, explanation, (url) =>
      url.searchParams.get('scope') === 'buyer_history'
        ? jsonResponse({ code: 'dataset_changed', message: '', details: [], correlation_id: 'test' }, 409)
        : null,
    )
    renderPage()
    expect(await screen.findByText('Дані оновилися. Відкрийте стрічку та оберіть процедуру знову.')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: /після дати процедури/i })).toHaveTextContent('Активний')
  })

  it('дозавантажує доступний scope при помилці історії замовника', async () => {
    const user = userEvent.setup()
    const fetchMock = stubApi(detail(), 200, explanation, (url) => {
      if (url.searchParams.get('scope') === 'buyer_history') {
        return jsonResponse({ code: 'unavailable', message: '', details: [], correlation_id: 'test' }, 503)
      }
      const last = url.searchParams.has('cursor')
      return jsonResponse({
        ...monitorings,
        items: [
          { ...monitorings.items[1], id: last ? 'last' : 'first', raw_status: last ? 'last-page' : 'first-page' },
        ],
        has_more: !last,
        next_cursor: last ? null : 'next-tender',
      })
    })
    renderPage()
    await screen.findByText('у джерелі: first-page')
    await user.click(await screen.findByRole('button', { name: 'Показати ще' }))
    expect(await screen.findByText('у джерелі: last-page')).toBeInTheDocument()
    expect(screen.getByText('у джерелі: first-page')).toBeInTheDocument()
    expect(await screen.findByText('Усі доступні записи показано. Частина даних недоступна.')).toHaveFocus()
    const calls = fetchMock.mock.calls.map(
      ([input]) => new URL(input instanceof Request ? input.url : String(input), 'http://localhost'),
    )
    expect(calls.filter((url) => url.searchParams.get('scope') === 'buyer_history')).toHaveLength(1)
    expect(calls.find((url) => url.searchParams.get('cursor') === 'next-tender')?.searchParams.get('dataset_id')).toBe(
      'dataset-1',
    )
  })
})

function stubViewport(wide: boolean) {
  vi.stubGlobal('matchMedia', () => ({
    matches: wide,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  }))
}

describe('висновок експерта в картці', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    ownCases = []
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    ownCases = []
  })

  it('на широкому екрані показує робочий стан у бічній панелі', async () => {
    stubApi(detail())
    stubViewport(true)
    ownCases = [makeCase({ tender_id: TENDER_ID })]
    // stubViewport після stubApi лишає fetch заглушки, бо stubGlobal замінює лише matchMedia.
    renderPage()

    const aside = await screen.findByRole('complementary', { name: 'Моя перевірка' })
    expect(await within(aside).findByRole('heading', { name: 'Робочий стан' })).toBeInTheDocument()
  })

  it('на вузькому екрані веде до окремої сторінки перевірки', async () => {
    stubApi(detail())
    stubViewport(false)
    ownCases = [makeCase({ tender_id: TENDER_ID })]
    renderPage()

    const link = await screen.findByRole('link', { name: 'Відкрити перевірку' })
    expect(link).toHaveAttribute('href', '/cases/00000000-0000-4000-8000-000000000001')
    expect(screen.queryByRole('heading', { name: 'Робочий стан' })).toBeNull()
  })

  it('без розпочатої перевірки пропонує її почати, а не показує заглушку', async () => {
    stubApi(detail())
    stubViewport(true)
    renderPage()

    expect(await screen.findByRole('button', { name: 'Почати перевірку' })).toBeInTheDocument()
    expect(screen.queryByText(/з’явиться в наступній версії/)).toBeNull()
  })
})
