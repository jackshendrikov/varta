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
  it('додаткові сигнали розшифровують категорії, індекси й неузгоджені дати', async () => {
    stubApi(
      detail({
        regime_date: '2024-12-20',
        signals: [
          ['month', 14],
          ['disclosure_code', 3],
          ['december_weight', 0.6],
          ['days_to_award', -2],
        ].map(([key, value]) => ({ key, value, label: key, state: 'observed', as_of: '2024-12-20', reason: null })),
      }),
    )
    renderPage()
    expect(await screen.findByText('Грудень', { exact: true })).toBeVisible()
    expect(screen.getByText('0,6 - індекс перевищення')).toBeVisible()
    expect(screen.getByText('Неузгоджені дати: договір на 2 дн. раніше процедури')).toBeVisible()
    const month = screen.getByText('Місяць закупівлі').closest('li')!
    await userEvent.click(within(month).getByText('Що означає показник'))
    expect(within(month).getByText('Дата відліку: 20.12.2024.')).toBeVisible()
    expect(month.querySelector('details > div')).toHaveClass('space-y-2')
  })

  beforeEach(() => {
    vi.unstubAllGlobals()
    ownCases = []
    sessionStorage.clear()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    sessionStorage.clear()
  })

  it('показує рівень і правила для процедури без бала та правовий контекст', async () => {
    stubApi(
      detail({
        score: null,
        score_unavailable_reason: 'outside_model_support',
        indicator_level: 2,
        watchlist_rules: [
          {
            code: 'I2',
            title: 'Сума під порогом',
            state: 'fired',
            threshold: null,
            series: null,
            buyer: null,
            pair: null,
          },
        ],
        legal_context: null,
        legal_context_unavailable_reason: 'Валюту не підтримано',
      }),
    )
    renderPage()
    expect(await screen.findByText('Рівень I-2')).toBeVisible()
    expect(screen.getByRole('list', { name: 'Спрацьовані правила' })).toHaveTextContent('Сума в межах 1% під порогом')
    expect(screen.getByRole('heading', { name: 'Правовий контекст' })).toBeVisible()
    expect(screen.getByText(/Норму не визначено: валюту не підтримано/)).toBeVisible()
  })

  it('для оціненої процедури зі спрацьованим правилом порога попереджає, що бал і правило незалежні', async () => {
    const rule = (code: 'I2' | 'I3') => ({
      code,
      title: code,
      state: 'fired' as const,
      threshold: null,
      series: null,
      buyer: null,
      pair: null,
    })
    stubApi(detail({ watchlist_rules: [rule('I2'), rule('I3')] }))
    renderPage()

    const note = await screen.findByRole('note')
    expect(note).toHaveTextContent('Бал і правила порога незалежні')
    expect(note).toHaveTextContent('не підвищує бал за близькість суми до порога')
    expect(note).toHaveTextContent('ця ознака може навіть його знижувати')
  })

  it('без правил порога попередження про незалежність бала немає', async () => {
    stubApi(
      detail({
        watchlist_rules: [
          { code: 'I3', title: 'I3', state: 'fired', threshold: null, series: null, buyer: null, pair: null },
        ],
      }),
    )
    renderPage()

    expect(await screen.findByRole('list', { name: 'Спрацьовані правила' })).toBeVisible()
    expect(screen.queryByRole('note')).not.toBeInTheDocument()
  })

  it('для процедури без бала попередження немає, бо порівнювати з балом нічого', async () => {
    stubApi(
      detail({
        score: null,
        score_unavailable_reason: 'outside_model_support',
        indicator_level: 2,
        watchlist_rules: [
          { code: 'I2', title: 'I2', state: 'fired', threshold: null, series: null, buyer: null, pair: null },
        ],
      }),
    )
    renderPage()

    expect(await screen.findByText('Рівень I-2')).toBeVisible()
    expect(screen.queryByRole('note')).not.toBeInTheDocument()
  })

  it('заголовком є код закупівлі, а під ним предмет за CPV', async () => {
    stubApi(detail({ title: null, code: 'UA-2025-06-23-005819-a', cpv: '09130' }))
    renderPage()

    expect(await screen.findByRole('heading', { level: 1, name: 'UA-2025-06-23-005819-a' })).toBeVisible()
    expect(screen.getByText('CPV 09130')).toBeVisible()
  })

  it('кожну секцію можна згорнути з клавіатури, заголовок лишається видимим, а вибір живе до кінця сесії', async () => {
    stubApi(detail())
    const user = userEvent.setup()
    const { unmount } = renderPage()

    const toggle = await screen.findByRole('button', { name: 'Правовий контекст' })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const body = document.getElementById(toggle.getAttribute('aria-controls') ?? '') as HTMLElement
    expect(body).toBeVisible()
    for (const name of ['Пріоритет перевірки', 'Реквізити', 'Пояснення бала', 'Моніторинги', 'Моя перевірка']) {
      expect(screen.getByRole('button', { name })).toHaveAttribute('aria-expanded', 'true')
    }

    toggle.focus()
    await user.keyboard('{Enter}')

    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(body).not.toBeVisible()
    expect(screen.getByRole('heading', { name: 'Правовий контекст' })).toBeVisible()
    unmount()

    renderPage()
    expect(await screen.findByRole('button', { name: 'Правовий контекст' })).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByRole('button', { name: 'Реквізити' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('показує внески з обома знаками, пропуски та таблицю без sigmoid для кожного внеску', async () => {
    stubApi(detail())
    renderPage()

    const table = await screen.findByRole('table', { name: /внески/i })
    const amountRow = within(table).getByRole('row', { name: /Сума процедури/ })
    const regionRow = within(table).getByRole('row', { name: /Регіон/ })

    expect(within(amountRow).getByText('+0,700')).toBeInTheDocument()
    expect(within(regionRow).getByText('−0,200')).toBeInTheDocument()
    expect(within(regionRow).getByText('Значення не знайдено, модель підставила типове')).toBeInTheDocument()
    expect(within(regionRow).getByText('Значення не збережене')).toBeInTheDocument()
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
    expect(screen.getByText('Вище, ніж у 87% процедур близької суми')).toBeInTheDocument()
    const raw = screen.getByText(/Бал моделі:/)
    expect(raw).toHaveTextContent('0,378')
    expect(raw).toHaveTextContent('не ймовірність порушення')
    expect(screen.queryByText(/\/ 1$/)).toBeNull()
    const signals = screen.getByRole('heading', { name: 'Предметні індикатори' }).closest('section') as HTMLElement
    expect(within(signals).getByText('Виявлено')).toBeInTheDocument()
    expect(within(signals).getByText('Не зафіксовано')).toBeInTheDocument()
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
    expect(screen.getByText(/від 99,5 тис. до 105 млн грн/)).toBeInTheDocument()
    expect(screen.getByText(/Модельного бала для цієї процедури немає/)).toBeInTheDocument()
    expect(screen.getByText('Виявлено')).toBeInTheDocument()
    expect(screen.getByText('Не зафіксовано')).toBeInTheDocument()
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
    expect(screen.getByText(/індикаторів для цієї процедури в даних немає/)).toBeInTheDocument()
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
    expect(within(after).getByText(/модель його не враховувала/i)).toBeInTheDocument()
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
      const end = screen.getAllByRole('status').find((node) => node.textContent === 'Усі записи показано.')
      expect(end).toHaveFocus()
      // Кінцевий напис лишається лише для скрінрідерів і не з’являється на екрані.
      expect(end).toHaveClass('sr-only')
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
    expect(await screen.findByText('Усі записи показано.')).toHaveFocus()
    const calls = fetchMock.mock.calls.map(
      ([input]) => new URL(input instanceof Request ? input.url : String(input), 'http://localhost'),
    )
    expect(calls.filter((url) => url.searchParams.get('scope') === 'buyer_history')).toHaveLength(1)
    expect(calls.find((url) => url.searchParams.get('cursor') === 'next-tender')?.searchParams.get('dataset_id')).toBe(
      'dataset-1',
    )
  })
})

const verdictExplanation = {
  explanation: {
    model_id: 'additive_context_support_v2',
    explanation_space: 'log_odds',
    base_value: -1,
    raw_score: 0.4,
    output_link: 'sigmoid',
    model_artifact_sha256: sha,
    score: '0.598687660',
    contributions: [
      {
        feature: 'in_salient_band_1pct',
        label: 'технічний опис',
        contribution: 0.8,
        model_value: 1,
        observed: true,
        raw_value: 1,
        raw_unavailable_reason: null,
      },
      {
        feature: 'audit_positive_outcomes_365d',
        label: 'технічний опис',
        contribution: 0.5,
        model_value: 2,
        observed: true,
        raw_value: 2,
        raw_unavailable_reason: null,
      },
      {
        feature: 'pair_first_time',
        label: 'технічний опис',
        contribution: 0.4,
        model_value: 0,
        observed: true,
        raw_value: 0,
        raw_unavailable_reason: null,
      },
      {
        feature: 'method_code',
        label: 'технічний опис',
        contribution: -0.3,
        model_value: 3,
        observed: true,
        raw_value: 'reporting',
        raw_unavailable_reason: null,
      },
    ],
  },
  unavailable_reason: null,
}

function signal(overrides: Record<string, unknown>) {
  return {
    key: 'pair_first_time',
    label: 'Технічний опис',
    value: 0,
    state: 'observed',
    unit: 'indicator',
    reason: null,
    window_days: null,
    as_of: '2024-03-01',
    rule_version: 'v1',
    source_artifact: 'artifact',
    support: null,
    ...overrides,
  }
}

describe('людський висновок і пояснення факторів', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    ownCases = []
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('на верху картки називає групу та причини лише з реальних додатних внесків', async () => {
    stubApi(detail({ score: '0.598687660', priority_band: 'A', top_1pct: false }), 200, verdictExplanation)
    renderPage()

    const verdict = await screen.findByRole('region', { name: 'Короткий висновок' })
    expect(verdict).toHaveTextContent('групи найвищого пріоритету')
    expect(verdict).toHaveTextContent('нагадує випадки, де аудитори знаходили порушення')
    expect(await within(verdict).findByText(/Найбільше підвищили бал/)).toHaveTextContent(
      'сума лише трохи нижча за поріг; у замовника за останній рік перевірки знаходили порушення.',
    )
    // Прапорець зі значенням 0 і від’ємний внесок не стають причинами.
    expect(verdict).not.toHaveTextContent('раніше разом не працювали')
    expect(verdict).not.toHaveTextContent('спосіб проведення')
    expect(verdict).not.toHaveTextContent('не ймовірність порушення')
  })

  it('не називає причин, коли внески не відтворюють бал', async () => {
    stubApi(detail({ score: '0.598687660', priority_band: 'B' }), 200, {
      ...verdictExplanation,
      explanation: { ...verdictExplanation.explanation, score: '0.100000000' },
    })
    renderPage()

    const verdict = await screen.findByRole('region', { name: 'Короткий висновок' })
    await screen.findByRole('alert', { name: /пояснення/i })
    expect(verdict).toHaveTextContent('групи середнього пріоритету')
    expect(verdict).not.toHaveTextContent('Найбільше підвищили бал')
  })

  it('для нескорованої процедури не будує висновку', async () => {
    stubApi(detail({ score: null, score_unavailable_reason: 'insufficient_inputs' }))
    renderPage()

    await screen.findByText('Недостатньо вхідних даних для оцінки')
    expect(screen.queryByRole('region', { name: 'Короткий висновок' })).toBeNull()
  })

  it('пояснює фактор простою мовою без службових слів і показує прапорці текстом', async () => {
    const user = userEvent.setup()
    stubApi(detail({ score: '0.598687660' }), 200, verdictExplanation)
    renderPage()

    const table = await screen.findByRole('table', { name: /внески/i })
    const band = within(table).getByRole('row', { name: /Сума в межах 1% під порогом/ })
    const pair = within(table).getByRole('row', { name: /Перша взаємодія замовника з постачальником/ })
    expect(within(band).getByText('Виявлено')).toBeInTheDocument()
    expect(within(pair).getByText('Не зафіксовано')).toBeInTheDocument()

    await user.click(within(band).getByText('Про цей фактор'))
    expect(within(band).getByText(/лише трохи \(до 1%\) нижча за поріг/)).toBeVisible()
    expect(within(band).getByText(/підвищив бал, тобто зробив її більш схожою/)).toBeVisible()
    expect(table.textContent).not.toMatch(/страт|процентил|логарифм|навчальн|словника|згладжен/i)
  })

  it('додаткові сигнали розрізняють «Не зафіксовано», «Виявлено», «Немає даних» і числа з одиницею', async () => {
    stubApi(
      detail({
        signals: [
          signal({ key: 'pair_first_time', value: 0 }),
          signal({ key: 'series_sum_crosses_threshold', value: 1 }),
          signal({ key: 'buyer_hhi_window', value: null, state: 'missing', reason: 'Значення не спостережено' }),
          signal({ key: 'days_to_award', value: 12 }),
        ],
      }),
    )
    renderPage()

    const heading = await screen.findByRole('heading', { name: 'Додаткові сигнали' })
    const card = heading.closest('section') as HTMLElement
    expect(within(card).getByText('Не зафіксовано', { selector: 'span' })).toBeInTheDocument()
    expect(within(card).getByText('Виявлено', { selector: 'span' })).toBeInTheDocument()
    expect(within(card).getByText('Немає даних', { selector: 'span' })).toBeInTheDocument()
    expect(within(card).getByText('12 дн.')).toBeInTheDocument()
    expect(within(card).queryByText('Спостережено')).toBeNull()
  })

  it('моніторинг веде на сторінку моніторингів закупівлі на Prozorro за її публічним кодом', async () => {
    const key = 'a1b2c3d4e5f60718293a4b5c6d7e8f90'
    const history = monitorings.items[0]
    stubApi(detail({ code: 'UA-2025-06-23-005819-a' }), 200, explanation, (url) =>
      url.searchParams.get('scope') === 'tender'
        ? jsonResponse({ ...monitorings, items: [{ ...monitorings.items[1], id: key }] })
        : jsonResponse({
            ...monitorings,
            items: [
              { ...history, id: 'c'.repeat(32), tender_id: 'b'.repeat(32), tender_code: 'UA-2024-01-02-000001-b' },
              // Без коду закупівлі в відповіді або з ключем іншого вигляду адреси на Prozorro немає.
              { ...history, id: 'd'.repeat(32), tender_id: 'e'.repeat(32) },
              { ...history, id: 'm-short', tender_id: 'f'.repeat(32), tender_code: 'UA-2024-01-02-000002-a' },
            ],
          }),
    )
    renderPage()

    await screen.findByRole('region', { name: /після дати процедури/i })
    const links = await screen.findAllByRole('link', { name: /Відкрити моніторинг на Prozorro/ })
    expect(links.map((link) => link.getAttribute('href')).sort()).toEqual([
      `https://prozorro.gov.ua/uk/tender/UA-2024-01-02-000001-b/monitorings#monitoring-${'c'.repeat(32)}`,
      `https://prozorro.gov.ua/uk/tender/UA-2025-06-23-005819-a/monitorings#monitoring-${key}`,
    ])
    for (const link of links) {
      expect(link).toHaveAttribute('target', '_blank')
      expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    }
    expect(screen.queryByRole('link', { name: /ДАСУ/ })).toBeNull()
    // Інші процедури замовника без адреси на Prozorro ведуть до власних карток.
    expect(
      screen.getAllByRole('link', { name: 'Відкрити процедуру' }).map((link) => link.getAttribute('href')),
    ).toEqual([`/tenders/${'e'.repeat(32)}`, `/tenders/${'f'.repeat(32)}`])
  })

  it('показує регіон замовника в шапці й реквізитах, а службовий код регіону приховує', async () => {
    stubApi(detail({ region: 'Одеська область', cpv: '09130' }))
    const { unmount } = renderPage()

    await screen.findByRole('heading', { level: 1 })
    expect(screen.getAllByText(/Одеська область/).length).toBeGreaterThanOrEqual(2)
    expect(screen.getByText('Регіон замовника')).toBeVisible()
    unmount()

    stubApi(detail({ region: '0000000' }))
    renderPage()
    await screen.findByRole('heading', { level: 1 })
    expect(screen.queryByText('Регіон замовника')).toBeNull()
    expect(screen.queryByText(/0000000/)).toBeNull()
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
