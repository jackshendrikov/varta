import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { formatDate } from '@/lib/format'
import { BuyerPage } from './buyer-page'

const BUYER_ID = '00000001'
const sha = 'a'.repeat(64)

const coverage = {
  observed: 800,
  eligible: 1000,
  unit: 'procedures',
  status: 'partial',
  reason: null,
}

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
  coverage,
  demo: false,
}

function profile(overrides: Record<string, unknown> = {}) {
  return {
    id: BUYER_ID,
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
    coverage,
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

const activity = {
  currency: 'UAH',
  date_from: '2024-01-01',
  date_to: '2024-03-01',
  exclusions: [],
  points: [
    {
      month: '2024-01',
      state: 'observed',
      count: 3,
      amount: { amount: '150000.00', currency: 'UAH' },
      coverage,
      disclosure: 'mandatory',
      reason: null,
    },
    {
      month: '2024-02',
      state: 'unobserved',
      count: null,
      amount: null,
      coverage,
      disclosure: 'mandatory',
      reason: 'not_published',
    },
  ],
}

const concentration = {
  currency: 'UAH',
  date_from: '2024-01-01',
  date_to: '2024-03-01',
  points: [
    {
      as_of: '2024-01-01',
      state: 'observed',
      hhi: 0.42,
      top_supplier_share: 0.6,
      window_days: 365,
      window_start: '2023-01-01',
      support: 12,
      reason: null,
      coverage,
      award_dates_observed: 12,
      left_censored: false,
      deferred_censored: false,
      date_field: 'regime_date',
    },
    {
      as_of: '2024-02-01',
      state: 'censored',
      hhi: null,
      top_supplier_share: null,
      window_days: 365,
      window_start: '2023-02-01',
      support: 0,
      reason: 'left_censored',
      coverage,
      award_dates_observed: 0,
      left_censored: true,
      deferred_censored: false,
      date_field: 'regime_date',
    },
  ],
}

const supplierSummary = {
  buyer_id: BUYER_ID,
  n_procedures: 5,
  procedure_amount: { amount: '500000.00', currency: 'UAH' },
  attributed_amount: { amount: '400000.00', currency: 'UAH' },
  unattributed_amount: { amount: '100000.00', currency: 'UAH' },
  unattributed_n_procedures: 1,
  unattributed_tender_ids: ['t-unattributed'],
  coverage,
  money_coverage: coverage,
}

function supplier(id: string, overrides: Record<string, unknown> = {}) {
  return {
    id_hash: id,
    name: null,
    n_tenders: 4,
    amount: { amount: '400000.00', currency: 'UAH' },
    share: 0.8,
    attribution: 'known',
    coverage,
    ...overrides,
  }
}

const monitoring = {
  id: 'm-1',
  tender_id: 't-1',
  scope: 'buyer_history',
  raw_status: 'Завершено у джерелі',
  status: 'completed',
  conclusion: null,
  conclusion_published_at: null,
  observed_at: null,
  modified_at: null,
  focal_date: '2024-03-01',
  temporal_relation: 'before_focal',
  available_to_model: true,
  coverage,
}

const series = {
  id: 'series-1',
  buyer_id: BUYER_ID,
  supplier_id_hash: 'hash-1',
  cpv: '09130000',
  currency: 'UAH',
  focal_date: '2024-03-01',
  window_start: '2024-02-01',
  window_days: 30,
  bounds: 'inclusive',
  rule_version: 'splitting-30d-v1',
  n_members: 3,
  amount: { amount: '300000.00', currency: 'UAH' },
  crosses_threshold: true,
  exclusions: [],
  coverage,
}

const member = {
  id: 'member-1',
  code: 'SYNTH-1',
  title: 'Синтетична закупівля члена',
  buyer: { id: BUYER_ID, name: 'Синтетичний замовник А' },
  category: 'goods',
  cpv: '09130000',
  disclosure: 'mandatory',
  enriched: true,
  procurement_method_type: 'reporting',
  reference_n: 1000,
  regime_date: '2024-03-01',
  region: null,
  score: '0.377540669',
  score_unavailable_reason: null,
  segment: 'A',
  tail_count: 3,
  tail_share: 0.003,
  tender_value: { amount: '100000.00', currency: 'UAH' },
}

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function pageOf(items: unknown[], extra: Record<string, unknown> = {}) {
  return {
    items,
    next_cursor: null,
    has_more: false,
    dataset_id: meta.dataset_id,
    meta,
    ...extra,
  }
}

// Адреса з виклику fetch: openapi-fetch передає Request, а не рядок.
function callUrl(input: RequestInfo | URL) {
  return new URL(input instanceof Request ? input.url : String(input), 'http://x')
}

type Handler = (url: URL) => Response | Promise<Response>

const base = `/api/v1/buyers/${BUYER_ID}`

// Типові відповіді; тест може замінити будь-який шлях через overrides.
function defaultHandlers(): Record<string, Handler> {
  return {
    [base]: () => jsonResponse({ data: profile(), meta }),
    [`${base}/activity`]: () => jsonResponse({ data: activity, meta }),
    [`${base}/concentration`]: () => jsonResponse({ data: concentration, meta }),
    [`${base}/suppliers`]: () =>
      jsonResponse({
        ...pageOf([supplier('hash-1', { name: null })]),
        summary: supplierSummary,
      }),
    [`${base}/monitorings`]: () => jsonResponse(pageOf([monitoring])),
    [`${base}/series`]: () => jsonResponse(pageOf([series])),
    [`/api/v1/series/${series.id}/members`]: () => jsonResponse(pageOf([member])),
  }
}

function stubApi(overrides: Record<string, Handler> = {}) {
  const handlers = { ...defaultHandlers(), ...overrides }
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = callUrl(input)
    const handler = handlers[url.pathname]
    if (handler) return handler(url)
    return jsonResponse(
      {
        code: 'resource_not_found',
        message: 'x',
        details: [],
        correlation_id: 'test',
      },
      404,
    )
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderPage(path = `/buyers/${BUYER_ID}`) {
  return render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <HistoryBack />
        <Routes>
          <Route path="/buyers/:id" element={<BuyerPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

function HistoryBack() {
  const navigate = useNavigate()
  return <button onClick={() => navigate(-1)}>Історія назад</button>
}

// Чекає виклику з потрібним шляхом (і параметром, якщо задано): запити йдуть асинхронно.
async function waitForCall(
  fetchMock: ReturnType<typeof vi.fn>,
  pathname: string,
  param?: string,
  value?: string,
): Promise<URL> {
  const find = () =>
    fetchMock.mock.calls
      .map(([input]) => callUrl(input as RequestInfo | URL))
      .filter((url) => url.pathname === pathname)
      .find((url) => !param || url.searchParams.get(param) === value)
  await vi.waitFor(() => {
    if (!find()) throw new Error(`немає виклику ${pathname}`)
  })
  return find() as URL
}

/** Таблиці огляду типово згорнуті: розгортає потрібну й повертає її. */
async function openTable(name: RegExp): Promise<HTMLElement> {
  const source = name.source
  await userEvent.click(await screen.findByRole('button', { name: new RegExp(`Показати таблицю: ${source}`, 'i') }))
  return screen.getByRole('table', { name })
}

describe('профіль замовника', () => {
  it('показує текстові причини пропуску й цензурування з реального контракту', async () => {
    const missingReason = 'Спостереження за цей місяць у вибраному режимі відсутні'
    const censoredReason = 'Портфель перетинає неповний період спостереження або відкладене розкриття'
    stubApi({
      [`${base}/activity`]: () =>
        jsonResponse({
          data: { ...activity, points: [{ ...activity.points[1], reason: missingReason }] },
          meta,
        }),
      [`${base}/concentration`]: () =>
        jsonResponse({
          data: {
            ...concentration,
            points: [{ ...concentration.points[0], state: 'censored', reason: censoredReason }],
          },
          meta,
        }),
    })
    renderPage()
    expect(await screen.findByText(missingReason)).toBeInTheDocument()
    expect(await screen.findByText(censoredReason)).toBeInTheDocument()
  })
  it('не повторює несумісний місячний зріз і пояснює, як змінити період', async () => {
    stubApi({
      [`${base}/activity`]: () =>
        jsonResponse({ code: 'invalid_query', message: '', details: [], correlation_id: 'test' }, 422),
    })
    renderPage()
    expect(await screen.findByText(/для місячних графіків оберіть повні місяці/i)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Спробувати знову' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Скинути' })).toBeInTheDocument()
  })
  beforeEach(() => {
    vi.unstubAllGlobals()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('показує реквізити й покриття замовника', async () => {
    stubApi()
    renderPage()

    expect(await screen.findByRole('heading', { name: 'Синтетичний замовник А' })).toBeInTheDocument()
    expect(screen.getByText(/Частина даних недоступна/)).toBeInTheDocument()
  })

  it('запитує активність і концентрацію в UAH з порівнянними місяцями', async () => {
    const fetchMock = stubApi()
    renderPage()
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })

    const activityCall = await waitForCall(fetchMock, `${base}/activity`)
    expect(activityCall.searchParams.get('currency')).toBe('UAH')
    expect(activityCall.searchParams.get('comparison')).toBe('comparable')
    const concentrationCall = await waitForCall(fetchMock, `${base}/concentration`)
    expect(concentrationCall.searchParams.get('currency')).toBe('UAH')
  })

  it('не показує непостережений місяць нулем', async () => {
    stubApi()
    renderPage()

    const table = await openTable(/активність/i)
    const february = within(table).getByRole('row', { name: /лютий 2024/i })
    // Стан, кількість і сума: усі три клітинки без нуля.
    const cells = within(february).getAllByRole('cell')
    // Стан може мати причину поруч; кількість і сума порожні без нуля.
    expect(cells[0]).toHaveTextContent('Немає даних')
    expect(cells[1]).toHaveTextContent(/^Немає даних$/)
    expect(cells[2]).toHaveTextContent(/^Немає даних$/)
  })

  it('малює графік місячної активності, а таблицю з тими самими даними ховає під кнопкою', async () => {
    stubApi()
    renderPage()

    expect(
      await screen.findByRole('img', {
        name: /кількість процедур по місяцях/i,
      }),
    ).toBeInTheDocument()
    expect(screen.queryByRole('table', { name: /активність/i })).toBeNull()
    const toggle = screen.getByRole('button', { name: /Показати таблицю: активність/i })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')

    await userEvent.click(toggle)

    expect(screen.getByRole('table', { name: /активність/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Сховати таблицю: активність/i })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
  })

  it('малює графік концентрації без з’єднання цензурованих точок', async () => {
    stubApi()
    renderPage()

    expect(
      await screen.findByRole('img', {
        name: /індекс концентрації \(HHI\) і частка найбільшого постачальника/i,
      }),
    ).toBeInTheDocument()
    const table = await openTable(/концентрація/i)
    expect(within(table).getByText('Неповні дані')).toBeInTheDocument()
  })

  it('застосовує період і CPV до запиту профілю', async () => {
    const fetchMock = stubApi()
    renderPage()
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })

    await userEvent.type(screen.getByLabelText('Код CPV'), '09130')
    await userEvent.click(screen.getByRole('button', { name: 'Застосувати' }))

    const call = await waitForCall(fetchMock, base, 'cpv', '09130')
    expect(call.searchParams.get('cpv')).toBe('09130')
  })

  it('пояснює, що період і CPV не діють на місячну активність', async () => {
    stubApi()
    renderPage(`/buyers/${BUYER_ID}?cpv=09130`)

    expect(await screen.findByText(/CPV сюди не застосовується/i)).toBeInTheDocument()
  })

  it('передає 90 днів у серії й не передає період до вкладки', async () => {
    const fetchMock = stubApi()
    renderPage(`/buyers/${BUYER_ID}?tab=series&from=2024-01-01`)
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })

    await userEvent.click(screen.getByRole('button', { name: '90 днів' }))

    const seriesCall = await waitForCall(fetchMock, `${base}/series`, 'view_days', '90')
    expect(seriesCall.searchParams.get('view_days')).toBe('90')
    expect(seriesCall.searchParams.has('date_from')).toBe(false)
    expect(seriesCall.searchParams.has('date_to')).toBe(false)
  })

  it('розгортає закупівлі серії й показує їх посиланням на картку процедури', async () => {
    stubApi()
    renderPage(`/buyers/${BUYER_ID}?tab=series`)

    await userEvent.click(await screen.findByRole('button', { name: /закупівлі серії/i }))

    const members = await screen.findByRole('table', { name: /закупівлі серії/i })
    expect(within(members).getByRole('link', { name: 'Синтетична закупівля члена' })).toHaveAttribute(
      'href',
      '/tenders/member-1',
    )
  })

  it('показує частку постачальника і окремо закупівлі без визначеного постачальника', async () => {
    stubApi()
    renderPage(`/buyers/${BUYER_ID}?tab=suppliers`)

    const table = await screen.findByRole('table', { name: /постачальники/i })
    const row = within(table).getByRole('row', { name: /Назва не вказана/ })
    expect(within(row).getByText('Назва не вказана')).toBeInTheDocument()
    const unattributed = screen.getByRole('region', {
      name: /без визначеного постачальника/i,
    })
    expect(within(unattributed).getByText(/100\D?000,00/)).toBeInTheDocument()
  })

  it('підвантажує наступну сторінку постачальників з курсором', async () => {
    const fetchMock = stubApi({
      [`${base}/suppliers`]: (url) =>
        jsonResponse(
          url.searchParams.get('cursor') === 'cursor-2'
            ? {
                ...pageOf([supplier('hash-2', { name: 'Другий постачальник' })]),
                summary: supplierSummary,
              }
            : {
                ...pageOf([supplier('hash-1', { name: 'Перший постачальник' })], {
                  next_cursor: 'cursor-2',
                  has_more: true,
                }),
                summary: supplierSummary,
              },
        ),
    })
    renderPage(`/buyers/${BUYER_ID}?tab=suppliers`)
    await screen.findByRole('cell', { name: /Перший постачальник/ })

    await userEvent.click(screen.getByRole('button', { name: 'Показати ще' }))

    expect(await screen.findByRole('cell', { name: /Другий постачальник/ })).toBeInTheDocument()
    const next = await waitForCall(fetchMock, `${base}/suppliers`, 'cursor', 'cursor-2')
    expect(next.searchParams.get('dataset_id')).toBe(meta.dataset_id)
  })

  it('підвантажує наступну сторінку моніторингів з курсором', async () => {
    stubApi({
      [`${base}/monitorings`]: (url) =>
        jsonResponse(
          url.searchParams.get('cursor') === 'cursor-m2'
            ? pageOf([{ ...monitoring, id: 'm-2', raw_status: 'Другий статус' }])
            : pageOf([monitoring], {
                next_cursor: 'cursor-m2',
                has_more: true,
              }),
        ),
    })
    renderPage(`/buyers/${BUYER_ID}?tab=monitorings`)
    await screen.findByText(/Завершено у джерелі/)

    await userEvent.click(screen.getByRole('button', { name: 'Показати ще' }))

    expect(await screen.findByText(/Другий статус/)).toBeInTheDocument()
  })

  it('при зміні набору даних список починається знову без старих курсорів', async () => {
    let stale = true
    const fetchMock = stubApi({
      [base]: () => jsonResponse({ data: profile(), meta: { ...meta, dataset_id: stale ? 'dataset-1' : 'dataset-2' } }),
      [`${base}/monitorings`]: (url) => {
        if (
          url.searchParams.get('cursor') === 'cursor-m2' ||
          (!stale && url.searchParams.get('dataset_id') !== 'dataset-2')
        ) {
          return jsonResponse(
            {
              code: 'dataset_changed',
              message: 'x',
              details: [],
              correlation_id: 'test',
            },
            409,
          )
        }
        return jsonResponse(
          pageOf([monitoring], {
            dataset_id: stale ? 'dataset-1' : 'dataset-2',
            next_cursor: 'cursor-m2',
            has_more: true,
          }),
        )
      },
    })
    renderPage(`/buyers/${BUYER_ID}?tab=monitorings`)
    await screen.findByText(/Завершено у джерелі/)

    await userEvent.click(screen.getByRole('button', { name: 'Показати ще' }))
    expect(await screen.findByText('Дані оновилися. Почніть список знову.')).toBeInTheDocument()

    stale = false
    await userEvent.click(screen.getByRole('button', { name: 'Почати знову' }))
    await vi.waitFor(() => {
      const restarted = fetchMock.mock.calls
        .map(([input]) => callUrl(input as RequestInfo | URL))
        .filter((url) => url.pathname === `${base}/monitorings`)
        .filter((url) => !url.searchParams.has('cursor'))
      expect(restarted.length).toBeGreaterThan(1)
      expect(restarted.at(-1)?.searchParams.get('dataset_id')).toBe('dataset-2')
    })
    expect(await screen.findByText(/Завершено у джерелі/)).toBeInTheDocument()
  })

  it('повернення через історію відновлює застосований CPV у формі', async () => {
    stubApi()
    renderPage()
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })
    await userEvent.type(screen.getByLabelText('Код CPV'), '09130')
    await userEvent.click(screen.getByRole('button', { name: 'Застосувати' }))
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })
    await userEvent.click(screen.getByRole('button', { name: 'Історія назад' }))
    await vi.waitFor(() => expect(screen.getByLabelText('Код CPV')).toHaveValue(''))
  })

  it('не показує старі агрегати під новим зрізом під час завантаження', async () => {
    let finish: ((response: Response) => void) | undefined
    stubApi({
      [base]: (url) =>
        url.searchParams.has('cpv')
          ? new Promise<Response>((resolve) => {
              finish = resolve
            })
          : jsonResponse({ data: profile(), meta }),
    })
    renderPage()
    await screen.findByRole('list', { name: 'Агрегати профілю' })
    await userEvent.type(screen.getByLabelText('Код CPV'), '09130')
    await userEvent.click(screen.getByRole('button', { name: 'Застосувати' }))
    expect(screen.queryByRole('list', { name: 'Агрегати профілю' })).toBeNull()
    finish?.(jsonResponse({ data: profile({ scope: 'filtered_catalog', cpv: '09130' }), meta }))
    await screen.findByRole('list', { name: 'Агрегати профілю' })
  })

  it('не називає завершений моніторинг відкритою справою', async () => {
    stubApi()
    renderPage(`/buyers/${BUYER_ID}?tab=monitorings`)

    const table = await screen.findByRole('region', {
      name: /моніторинги замовника/i,
    })
    expect(within(table).getByText('До дати процедури')).toBeInTheDocument()
    expect(within(table).getByText('Завершено', { exact: true })).toBeInTheDocument()
    expect(within(table).getByText(/у джерелі: Завершено у джерелі/)).toBeInTheDocument()
    expect(screen.queryByText(/відкрита справа/i)).toBeNull()
  })

  it('показує повідомлення, коли замовника немає в поточних даних', async () => {
    stubApi({
      [base]: () =>
        jsonResponse(
          {
            code: 'resource_not_found',
            message: 'Не знайдено',
            details: [],
            correlation_id: 'test',
          },
          404,
        ),
    })
    renderPage()

    expect(await screen.findByText('Замовника не знайдено в поточних даних.')).toBeInTheDocument()
  })
  it('показує агрегати профілю і застосований зріз', async () => {
    stubApi({
      [base]: () =>
        jsonResponse({
          data: profile({
            scope: 'filtered_catalog',
            cpv: '09130',
            date_from: '2024-01-01',
            date_to: '2024-12-31',
            top_amounts: [{ amount: '50000.00', currency: 'UAH' }],
          }),
          meta,
        }),
    })
    renderPage(`/buyers/${BUYER_ID}?cpv=09130`)

    const summary = await screen.findByRole('list', {
      name: 'Агрегати профілю',
    })
    expect(within(summary).getByText('Оцінено моделлю')).toBeInTheDocument()
    expect(within(summary).getByText('10%')).toBeInTheDocument()
    expect(within(summary).getByText('3,12%')).toBeInTheDocument()
    expect(within(summary).getByText('Частка з урахуванням обсягу')).toBeInTheDocument()
    expect(within(summary).queryByText(/поправк|скоров|портфел/i)).not.toBeInTheDocument()
    expect(within(summary).getByText('CPV 09130')).toBeInTheDocument()
    expect(within(summary).getByText(formatDate('2024-01-01'))).toBeInTheDocument()
  })

  it('при 422 лишає форму фільтрів і кнопку скидання', async () => {
    stubApi({
      [base]: () =>
        jsonResponse(
          {
            code: 'invalid_query',
            message: 'x',
            details: [],
            correlation_id: 'test',
          },
          422,
        ),
    })
    renderPage(`/buyers/${BUYER_ID}?from=2021-06-01`)

    expect(await screen.findByText('Зріз недоступний')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Скинути' })).toBeInTheDocument()
    expect(screen.getByLabelText('Від')).toBeInTheDocument()
  })

  it('відкидає неіснуючу календарну дату з адреси', async () => {
    const fetchMock = stubApi()
    renderPage(`/buyers/${BUYER_ID}?from=2024-13-45`)
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })

    const call = await waitForCall(fetchMock, base)
    expect(call.searchParams.has('date_from')).toBe(false)
  })

  it('передає період і dataset_id у вкладки огляду', async () => {
    const fetchMock = stubApi()
    renderPage(`/buyers/${BUYER_ID}?from=2024-01-01&to=2024-12-31`)
    await screen.findByRole('heading', { name: 'Синтетичний замовник А' })

    const activityCall = await waitForCall(fetchMock, `${base}/activity`)
    expect(activityCall.searchParams.get('date_from')).toBe('2024-01-01')
    expect(activityCall.searchParams.get('dataset_id')).toBe(meta.dataset_id)
  })

  it('показує виключення за назвою причини і вікно, яке повернув сервер', async () => {
    stubApi({
      [`${base}/activity`]: () =>
        jsonResponse({
          data: {
            ...activity,
            exclusions: [
              {
                reason: 'deferred_not_comparable',
                count: 120,
                unit: 'procedures',
                coverage,
              },
            ],
          },
          meta,
        }),
    })
    renderPage()

    const exclusions = await screen.findByRole('list', {
      name: 'Виключено з порівняння',
    })
    expect(within(exclusions).getByText(/Відкладене розкриття/)).toBeInTheDocument()
    expect(within(exclusions).getByText(/120/)).toBeInTheDocument()
    expect(screen.getByText(/лише закупівлі з обов’язковим розкриттям/i)).toBeInTheDocument()
  })

  it('помилка концентрації не ховає активність', async () => {
    stubApi({
      [`${base}/concentration`]: () =>
        jsonResponse(
          {
            code: 'dataset_unavailable',
            message: 'x',
            details: [],
            correlation_id: 'test',
          },
          503,
        ),
    })
    renderPage()

    expect(await openTable(/активність/i)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Концентрація постачальників' })).toBeInTheDocument()
    expect(screen.getAllByRole('alert').length).toBeGreaterThan(0)
  })

  it('концентрація показує кількість договорів, охоплення і причину неповного вікна людською мовою', async () => {
    stubApi()
    renderPage()

    const table = await openTable(/концентрація/i)
    expect(within(table).getByRole('columnheader', { name: /договорів у вікні/i })).toBeInTheDocument()
    expect(within(table).getByRole('columnheader', { name: /охоплено даними/i })).toBeInTheDocument()
    expect(within(table).getByText(/вікно починається раніше, ніж наявні дані/)).toBeInTheDocument()
    expect(within(table).queryByText(/цензур|left_censored/i)).not.toBeInTheDocument()
    expect(screen.getByText(/суми договорів/i)).toBeInTheDocument()
  })

  it('позначає серію з невизначеною атрибуцією і пояснює вікна', async () => {
    stubApi({
      [`${base}/series`]: () =>
        jsonResponse(
          pageOf([
            {
              ...series,
              coverage: { ...coverage, observed: 0 },
              crosses_threshold: null,
            },
          ]),
        ),
    })
    renderPage(`/buyers/${BUYER_ID}?tab=series`)

    expect(await screen.findByText('Постачальника не визначено')).toBeInTheDocument()
    expect(screen.getByText(/з датою за останні 365 днів до/i)).toBeInTheDocument()
    expect(screen.getByText(/сума серії сама по собі не означає порушення/i)).toBeInTheDocument()
  })

  it('моніторинг веде до своєї процедури і показує дату фокусу', async () => {
    stubApi()
    renderPage(`/buyers/${BUYER_ID}?tab=monitorings`)

    const link = await screen.findByRole('link', { name: 'Відкрити процедуру' })
    expect(link).toHaveAttribute('href', '/tenders/t-1')
    expect(screen.getByText(formatDate('2024-03-01'))).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: /Моніторинг на Prozorro/ })).toBeNull()
  })

  it('з публічним кодом закупівлі показує його й веде на моніторинг на Prozorro', async () => {
    const key = 'a'.repeat(32)
    stubApi({
      [`${base}/monitorings`]: () =>
        jsonResponse(pageOf([{ ...monitoring, id: key, tender_code: 'UA-2024-03-01-000001-a' }])),
    })
    renderPage(`/buyers/${BUYER_ID}?tab=monitorings`)

    expect(await screen.findByRole('link', { name: 'UA-2024-03-01-000001-a' })).toHaveAttribute('href', '/tenders/t-1')
    expect(screen.getByRole('link', { name: /Моніторинг на Prozorro/ })).toHaveAttribute(
      'href',
      `https://prozorro.gov.ua/uk/tender/UA-2024-03-01-000001-a/monitorings#monitoring-${key}`,
    )
  })

  it('процедури замовника без скорованих ведуть до каталогу з тим самим зрізом', async () => {
    stubApi({
      [base]: () =>
        jsonResponse({
          data: profile({ n_scored: 0, n_top_1pct: 0, top_share: null }),
          meta,
        }),
    })
    renderPage(`/buyers/${BUYER_ID}?cpv=09130`)

    const link = await screen.findByRole('link', { name: 'Процедури' })
    expect(link.getAttribute('href')).toContain('population=catalog')
    expect(link.getAttribute('href')).toContain('cpv=09130')
  })
  it('постачальник із частковою атрибуцією позначений, а сума має знаменник', async () => {
    stubApi({
      [`${base}/suppliers`]: () =>
        jsonResponse({
          ...pageOf([
            supplier('hash-9', {
              n_tenders: 5,
              attribution: 'unattributed',
              share: 0.4,
            }),
          ]),
          summary: supplierSummary,
        }),
    })
    renderPage(`/buyers/${BUYER_ID}?tab=suppliers`)

    const table = await screen.findByRole('table', { name: /постачальники/i })
    expect(within(table).getByText('Визначено частково')).toBeInTheDocument()
    expect(within(table).getByText('hash-9')).toBeInTheDocument()
    expect(screen.getByText(/від суми 500\D?000,00/)).toBeInTheDocument()
  })
})
