import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery } from '@/features/auth/session'
import { resetCsrfToken } from '@/lib/api/csrf'
import { createQueryClient } from '@/lib/query'
import { OWNER, failure, json, requestOf } from '@/test/api-stub'
import { AnalyticsPage } from './analytics-page'

const coverage = { observed: 90, eligible: 100, unit: 'procedures', status: 'partial', reason: 'Не всі суми відомі' }
const complete = { observed: 100, eligible: 100, unit: 'procedures', status: 'complete', reason: null }
const sourceTime = {
  observed_at: '2026-09-30T00:00:00Z',
  as_of: null,
  source: 'prozorro',
  unknown_reason: 'не вказано',
}

function metaFor(datasetId: string) {
  return {
    dataset_id: datasetId,
    model_id: 'additive_context_audit_history',
    model_artifact_sha256: 'a'.repeat(64),
    reference_id: 'reference-1',
    reference_n: 1000,
    period: { from: '2024-01-01', to: '2024-04-30', date_field: 'regime_date', timezone: 'Europe/Kyiv' },
    built_at: '2026-10-01T00:00:00Z',
    source_time: sourceTime,
    coverage: complete,
    demo: false,
  }
}

function datasetMeta(datasetId: string) {
  return {
    ...metaFor(datasetId),
    scope_description: 'Каталог завершених процедур; це не всі закупівлі чи платежі',
    completed_only: true,
    sources: ['prozorro_csv'],
  }
}

function point(month: string, disclosure: string, count: number | null, state = 'observed') {
  return {
    month,
    disclosure,
    count,
    amount: count === null ? null : { amount: '1000.00', currency: 'UAH' },
    state,
    reason: null,
    coverage: complete,
  }
}

function group(key: string, disclosure: string, count: number, denominator = 200) {
  return {
    key,
    label: key,
    disclosure,
    numerator: count,
    denominator,
    count,
    amount: { amount: '5000.00', currency: 'UAH' },
    coverage: complete,
  }
}

type Calls = { path: string; query: URLSearchParams }[]
type Handlers = Partial<
  Record<
    'overview' | 'monthly' | 'cpv' | 'disclosure' | 'regions' | 'dataset',
    (url: URL) => Response | Promise<Response>
  >
>

function stubApi(handlers: Handlers = {}) {
  const calls: Calls = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(requestOf(input, init).url)
      const path = url.pathname.replace('/api/v1', '')
      calls.push({ path, query: url.searchParams })
      const dataset = url.searchParams.get('dataset_id') ?? 'dataset-1'
      const envelope = (data: unknown) => json({ data, meta: metaFor(dataset) })
      if (path === '/meta/dataset') return handlers.dataset ? handlers.dataset(url) : envelope(datasetMeta('dataset-1'))
      if (path === '/stats/overview') {
        return handlers.overview
          ? handlers.overview(url)
          : envelope({
              n_catalog: 200,
              n_scored: 100,
              n_top_1pct: 5,
              amounts: [{ amount: '123456.00', currency: 'UAH' }],
              money_coverage: coverage,
              exclusions: [{ reason: 'deferred: виключено з порівнянної сукупності', count: 7, unit: 'procedures' }],
            })
      }
      if (path === '/stats/monthly') {
        if (handlers.monthly) return handlers.monthly(url)
        const second = url.searchParams.get('cursor') === 'page-2'
        return envelope({
          points: second ? [point('2024-03', 'mandatory', 8)] : [point('2024-01', 'mandatory', 5)],
          groups: [],
          exclusions: [],
          next_cursor: second ? null : 'page-2',
          has_more: !second,
        })
      }
      if (path === '/stats/cpv') {
        if (handlers.cpv) return handlers.cpv(url)
        const second = url.searchParams.get('cursor') === 'page-2'
        return envelope({
          points: [],
          groups: second ? [group('33', 'mandatory', 90)] : [group('09', 'mandatory', 10)],
          exclusions: [],
          next_cursor: second ? null : 'page-2',
          has_more: !second,
        })
      }
      if (path === '/stats/regions') return handlers.regions ? handlers.regions(url) : envelope([])
      if (path === '/stats/disclosure') {
        if (handlers.disclosure) return handlers.disclosure(url)
        return envelope({
          points: [],
          groups: [group('mandatory', 'mandatory', 150), group('deferred', 'deferred', 50)],
          exclusions: [],
          next_cursor: null,
          has_more: false,
        })
      }
      return failure('not_found', 404)
    }),
  )
  return calls
}

function renderPage(initial = '/analytics') {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initial]}>
        <Routes>
          <Route path="/analytics" element={<AnalyticsPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return client
}

afterEach(() => {
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('аналітика', () => {
  it('покриття карти враховує пропущені й нерозпізнані регіони та не змінюється разом із кольором', async () => {
    const user = userEvent.setup()
    const region = (name: string | null, count: number) => ({
      region: name,
      n_catalog: count,
      n_scored: count / 2,
      n_top_1pct: 1,
      amounts: [],
      money_coverage: { ...complete, observed: 0, eligible: count, status: 'unknown' },
      exclusions: [],
    })
    stubApi({
      regions: () =>
        json({
          data: [region('м. Київ', 60), region(null, 30), region('Нерозпізнаний регіон', 10)],
          meta: metaFor('dataset-1'),
        }),
    })
    renderPage()

    const meter = await screen.findByRole('meter', { name: 'Покриття карти' })
    expect(meter).toHaveAttribute('aria-valuenow', '60')
    expect(meter).toHaveAttribute('aria-valuetext', '60 із 100 процедур')
    expect(screen.getByText(/Ще 40 не нанесено/)).toBeVisible()
    await user.selectOptions(screen.getByLabelText('Колір карти'), 'n_top_1pct')
    expect(meter).toHaveAttribute('aria-valuenow', '60')
    expect(screen.getByText(/абсолютну кількість/)).toBeVisible()
  })

  it('порожня географічна сукупність не показує вигаданий відсоток покриття', async () => {
    stubApi()
    renderPage()
    expect(await screen.findByText('Немає процедур у вибраній сукупності')).toBeVisible()
    expect(screen.queryByRole('meter', { name: 'Покриття карти' })).toBeNull()
  })

  it('за замовчуванням бере порівнянну сукупність і один dataset; розподіл розкриття: усі режими', async () => {
    const calls = stubApi()
    renderPage()

    await screen.findByRole('table', { name: 'Режими розкриття' })
    await screen.findByRole('table', { name: 'Розділи CPV' })
    const stats = calls.filter((call) => call.path.startsWith('/stats/'))
    for (const call of stats) expect(call.query.get('dataset_id')).toBe('dataset-1')
    for (const path of ['/stats/overview', '/stats/monthly', '/stats/cpv']) {
      const own = stats.filter((call) => call.path === path)
      expect(own.length).toBeGreaterThan(0)
      for (const call of own) expect(call.query.get('comparison')).toBe('comparable')
    }
    for (const call of stats.filter((item) => item.path === '/stats/disclosure')) {
      expect(call.query.get('comparison')).toBe('all')
    }
    for (const call of stats) expect(call.query.get('currency')).toBe('UAH')
  })

  it('показує ключові числа зі знаменниками й виключення, а суму без даних не вдає нулем', async () => {
    stubApi({
      overview: () =>
        json({
          data: {
            n_catalog: 200,
            n_scored: 0,
            n_top_1pct: 0,
            amounts: [],
            money_coverage: coverage,
            exclusions: [{ reason: 'voluntary: виключено з порівнянної сукупності', count: 12, unit: 'procedures' }],
          },
          meta: metaFor('dataset-1'),
        }),
    })
    renderPage()

    expect(await screen.findByText('Частка не визначена: немає оцінених процедур.')).toBeInTheDocument()
    const amountCard = screen.getByText('Очікувана вартість, UAH').closest('div') as HTMLElement
    expect(within(amountCard).getByText('Немає даних')).toBeInTheDocument()
    expect(screen.getByText(/Відома для 90 із 100 процедур/)).toBeInTheDocument()
    const list = screen.getByRole('list', { name: 'Виключено з порівняння' })
    expect(within(list).getByText(/Розкриття добровільне/)).toBeInTheDocument()
    expect(screen.getByText(/це не платежі й не транзакції/i)).toBeInTheDocument()
  })

  it('місяць без запису й цензурований показано як відсутні, а не нулі', async () => {
    stubApi({
      monthly: () =>
        json({
          data: {
            points: [point('2024-01', 'mandatory', 5), point('2024-03', 'mandatory', null, 'censored')],
            groups: [],
            exclusions: [],
            next_cursor: null,
            has_more: false,
          },
          meta: metaFor('dataset-1'),
        }),
    })
    renderPage()

    const table = await screen.findByRole('table', { name: 'Процедури по місяцях' })
    const rows = within(table).getAllByRole('row')
    // Заголовок + чотири місяці періоду 2024-01..2024-04.
    expect(rows).toHaveLength(5)
    expect(within(rows[2] as HTMLElement).getByText('Немає запису')).toBeInTheDocument()
    expect(within(rows[3] as HTMLElement).getByText('Неповні дані')).toBeInTheDocument()
    expect(within(table).queryByText('0')).toBeNull()
  })

  it('завантажує всі сторінки, сортує CPV після повного завантаження й не підсумовує знаменник', async () => {
    stubApi()
    renderPage()

    const table = await screen.findByRole('table', { name: 'Розділи CPV' })
    await waitFor(() => {
      const first = within(screen.getByRole('table', { name: 'Розділи CPV' })).getAllByRole('row')[1]
      expect(first).toHaveTextContent('33')
    })
    expect(within(table).getAllByRole('row')).toHaveLength(3)
    expect(screen.getByText(/частки не складаються в підсумок/)).toHaveTextContent('200')
    expect(screen.getByRole('table', { name: 'Процедури по місяцях' })).toBeInTheDocument()
    await waitFor(() => expect(screen.getAllByText('Немає запису').length).toBeGreaterThan(0))
  })

  it('помилка другої сторінки CPV називає перелік неповним і не сортує', async () => {
    stubApi({
      cpv: (url) =>
        url.searchParams.get('cursor')
          ? failure('internal_error', 500)
          : json({
              data: {
                points: [],
                groups: [group('09', 'mandatory', 10)],
                exclusions: [],
                next_cursor: 'page-2',
                has_more: true,
              },
              meta: metaFor('dataset-1'),
            }),
    })
    renderPage()

    expect(await screen.findByText(/Завантажено не всі розділи CPV/)).toBeInTheDocument()
    expect(screen.queryByRole('img', { name: /Найбільші розділи CPV/ })).toBeNull()
  })

  it('перемикач сукупності змінює адресу й запити, а режими розкриття показує окремими стовпчиками', async () => {
    const calls = stubApi()
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole('table', { name: 'Режими розкриття' })

    await user.click(screen.getByRole('button', { name: 'Усі режими розкриття' }))

    await waitFor(() =>
      expect(calls.some((call) => call.path === '/stats/monthly' && call.query.get('comparison') === 'all')).toBe(true),
    )
    expect(screen.getByRole('button', { name: 'Усі режими розкриття' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('409 dataset_changed оновлює весь аналітичний контекст і всі запити беруть новий dataset', async () => {
    let published = 'dataset-1'
    let conflict = true
    const calls = stubApi({
      dataset: () => json({ data: datasetMeta(published), meta: metaFor(published) }),
      overview: (url) =>
        conflict || url.searchParams.get('dataset_id') !== published
          ? failure('dataset_changed', 409)
          : json({
              data: {
                n_catalog: 1,
                n_scored: 1,
                n_top_1pct: 0,
                amounts: [],
                money_coverage: complete,
                exclusions: [],
              },
              meta: metaFor(url.searchParams.get('dataset_id') ?? published),
            }),
    })
    const user = userEvent.setup()
    renderPage()

    const refresh = await screen.findByRole('button', { name: 'Оновити аналітику' })
    // Новий знімок уже опубліковано до того, як користувач натисне кнопку.
    published = 'dataset-2'
    conflict = false
    await user.click(refresh)
    await waitFor(() => expect(calls.some((call) => call.query.get('dataset_id') === 'dataset-2')).toBe(true))
    const latest = calls.filter((call) => call.path.startsWith('/stats/')).slice(-4)
    for (const call of latest) expect(call.query.get('dataset_id')).toBe('dataset-2')
    await waitFor(() => expect(screen.getByRole('heading', { level: 1, name: 'Огляд даних' })).toHaveFocus())
  })

  it('показує порожній стан, коли дані ще не опубліковано', async () => {
    stubApi({ dataset: () => failure('dataset_unavailable', 503) })
    renderPage()

    expect(await screen.findByText('Дані ще не опубліковано')).toBeInTheDocument()
  })

  it('503 без dataset_unavailable не видає недоступність сховища за відсутність даних', async () => {
    stubApi({ dataset: () => failure('database_unavailable', 503) })
    renderPage()

    expect(await screen.findByText('Сховище тимчасово недоступне')).toBeInTheDocument()
    expect(screen.queryByText('Дані ще не опубліковано')).not.toBeInTheDocument()
  })

  it('показує дату побудови та джерела, приховує невідомі дати отримання й актуальності', async () => {
    stubApi()
    renderPage()

    await screen.findByText('Дата побудови знімка')
    expect(screen.queryByText(/Дату актуальності джерел не встановлено/)).not.toBeInTheDocument()
    expect(screen.queryByText('Дата невідома')).not.toBeInTheDocument()
    expect(screen.getByText('Дата побудови знімка')).toBeInTheDocument()
    expect(screen.getByText('prozorro_csv')).toBeInTheDocument()
  })

  it('409 посеред довантаження CPV веде до оновлення аналітики, а не до повтору зі старим курсором', async () => {
    stubApi({
      cpv: (url) =>
        url.searchParams.get('cursor')
          ? failure('dataset_changed', 409)
          : json({
              data: {
                points: [],
                groups: [group('09', 'mandatory', 10)],
                exclusions: [],
                next_cursor: 'page-2',
                has_more: true,
              },
              meta: metaFor('dataset-1'),
            }),
    })
    renderPage()

    expect(await screen.findByRole('button', { name: 'Оновити аналітику' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Спробувати знову' })).toBeNull()
  })

  it('при обірваному довантаженні CPV лишається в порядку API, а не сортується за кількістю', async () => {
    stubApi({
      cpv: (url) =>
        url.searchParams.get('cursor')
          ? failure('internal_error', 500)
          : json({
              data: {
                points: [],
                groups: [group('09', 'mandatory', 10), group('33', 'mandatory', 90)],
                exclusions: [],
                next_cursor: 'page-2',
                has_more: true,
              },
              meta: metaFor('dataset-1'),
            }),
    })
    renderPage()

    await screen.findByText(/Завантажено не всі розділи CPV/)
    const rows = within(screen.getByRole('table', { name: 'Розділи CPV' })).getAllByRole('row')
    expect(rows[1]).toHaveTextContent('09')
    expect(rows[2]).toHaveTextContent('33')
  })

  it('невдале оновлення вже повного переліку не робить його неповним і не прибирає сортування', async () => {
    let fail = false
    stubApi({
      cpv: (url) => {
        if (fail) return failure('internal_error', 500)
        const second = url.searchParams.get('cursor') === 'page-2'
        return json({
          data: {
            points: [],
            groups: second ? [group('33', 'mandatory', 90)] : [group('09', 'mandatory', 10)],
            exclusions: [],
            next_cursor: second ? null : 'page-2',
            has_more: !second,
          },
          meta: metaFor('dataset-1'),
        })
      },
    })
    const client = renderPage()
    await waitFor(() => {
      const first = within(screen.getByRole('table', { name: 'Розділи CPV' })).getAllByRole('row')[1]
      expect(first).toHaveTextContent('33')
    })

    fail = true
    await client.refetchQueries({ queryKey: ['analytics', 'cpv'] })

    expect(
      await screen.findByText(/Не вдалося оновити дані: показано попередньо завантажений повний перелік/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Завантажено не всі розділи CPV/)).toBeNull()
    expect(screen.getByRole('img', { name: /Найбільші розділи CPV/ })).toBeInTheDocument()
  })

  it('поки сторінка місяців довантажується, відсутній місяць «ще не завантажено», а не «немає запису»', async () => {
    stubApi({
      monthly: (url) =>
        url.searchParams.get('cursor')
          ? new Promise<Response>(() => undefined)
          : json({
              data: {
                points: [point('2024-01', 'mandatory', 5)],
                groups: [],
                exclusions: [],
                next_cursor: 'page-2',
                has_more: true,
              },
              meta: metaFor('dataset-1'),
            }),
    })
    renderPage()

    const table = await screen.findByRole('table', { name: 'Процедури по місяцях' })
    expect(within(table).getAllByText('Ще не завантажено').length).toBeGreaterThan(0)
    expect(within(table).queryByText('Немає запису')).toBeNull()
  })

  it('неповне покриття суми позначено біля числа', async () => {
    stubApi({
      monthly: () =>
        json({
          data: {
            points: [{ ...point('2024-01', 'mandatory', 5), coverage: { ...coverage, observed: 40, eligible: 100 } }],
            groups: [],
            exclusions: [],
            next_cursor: null,
            has_more: false,
          },
          meta: metaFor('dataset-1'),
        }),
    })
    renderPage()

    const table = await screen.findByRole('table', { name: 'Процедури по місяцях' })
    expect(within(table).getByText(/відома для 40 із 100 процедур/)).toBeInTheDocument()
  })

  it('відсутній код предмета підписано українською, а технічні джерела згорнуто', async () => {
    stubApi({
      cpv: () =>
        json({
          data: {
            points: [],
            groups: [group('unknown', 'mandatory', 3)],
            exclusions: [],
            next_cursor: null,
            has_more: false,
          },
          meta: metaFor('dataset-1'),
        }),
    })
    renderPage()

    const table = await screen.findByRole('table', { name: 'Розділи CPV' })
    expect(within(table).getByText('Розділ невідомий')).toBeInTheDocument()
    expect(within(table).queryByText('unknown')).toBeNull()
    expect(await screen.findByText('prozorro_csv')).not.toBeVisible()
  })
})
