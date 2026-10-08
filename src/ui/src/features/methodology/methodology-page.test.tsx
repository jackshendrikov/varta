import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery } from '@/features/auth/session'
import { resetCsrfToken } from '@/lib/api/csrf'
import { createQueryClient } from '@/lib/query'
import { OWNER, failure, json, requestOf } from '@/test/api-stub'
import { MethodologyPage } from './methodology-page'

const complete = { observed: 1, eligible: 1, unit: 'procedures', status: 'complete', reason: null }
const meta = {
  dataset_id: 'dataset-1',
  model_id: 'additive_context_audit_history',
  model_artifact_sha256: 'a'.repeat(64),
  reference_id: 'reference-1',
  reference_n: 1000,
  period: { from: '2022-01-01', to: '2025-12-31', date_field: 'regime_date', timezone: 'Europe/Kyiv' },
  built_at: '2026-10-01T00:00:00Z',
  source_time: { observed_at: '2026-09-30T00:00:00Z', as_of: null, source: 'prozorro', unknown_reason: null },
  coverage: complete,
  demo: false,
}

function stubApi(options: { modelHash?: string; unpublished?: boolean; scoredShare?: number | null } = {}) {
  const published = {
    ...meta,
    ranking: { stratified: true, score_revision: null, scored_share: options.scoredShare ?? null },
  }
  const paths: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = new URL(requestOf(input, init).url).pathname
      paths.push(path)
      if (options.unpublished && path.startsWith('/api/v1/meta/')) {
        return failure('dataset_unavailable', 503)
      }
      if (path === '/api/v1/meta/dataset') {
        return json({
          data: { ...meta, scope_description: 'Опис', completed_only: true, sources: [] },
          meta: published,
        })
      }
      if (path === '/api/v1/meta/model') {
        return json({
          data: {
            model_id: 'additive_context_audit_history',
            artifact_sha256: options.modelHash ?? 'a'.repeat(64),
            feature_names: ['log_amount', 'audit_laplace_rate_365d'],
            training_period: { from: '2022-03-01', to: '2024-12-31' },
            explanation_space: 'log_odds',
            output_link: 'sigmoid',
            limitations: ['Бал не є ймовірністю порушення.'],
          },
          meta,
        })
      }
      return failure('not_found', 404)
    }),
  )
  return paths
}

function renderPage(signedIn: boolean) {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, signedIn ? OWNER : null)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <MethodologyPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('методика', () => {
  it('називає джерело CSV і показує формулу лише в розкривних деталях', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText(/опублікованого на Kaggle/)).toBeInTheDocument()
    const details = screen.getByText(/Як обчислюється бал/).closest('details')
    expect(details).not.toHaveAttribute('open')
    expect(details).toHaveTextContent('sigmoid')
  })

  it('гостю показує статичний текст і не звертається до закритих ендпоінтів', async () => {
    const paths = stubApi()
    renderPage(false)

    expect(screen.getByRole('heading', { name: 'Модель і її межі' })).toBeInTheDocument()
    expect(screen.getByText(/показуються після входу/)).toBeInTheDocument()
    // Запит пішов би асинхронно (middleware клієнта), тож перед перевіркою даємо черзі спрацювати.
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(paths.filter((path) => path.startsWith('/api/v1/meta'))).toEqual([])
  })

  it('після входу показує модель, навчання й обмеження з API; назви ознак у згорнутому блоці', async () => {
    stubApi()
    const user = userEvent.setup()
    renderPage(true)

    expect(await screen.findByText('a'.repeat(64))).toBeInTheDocument()
    expect(screen.getByText(/01\.03\.2022/)).toBeInTheDocument()
    expect(screen.getByText('Бал не є ймовірністю порушення.')).toBeInTheDocument()
    expect(screen.queryByText('Дату актуальності джерел не встановлено')).not.toBeInTheDocument()
    expect(screen.queryByText('Дата невідома')).not.toBeInTheDocument()
    const details = screen.getByText(/Технічні назви ознак \(2\)/).closest('details') as HTMLElement
    expect(details).not.toHaveAttribute('open')
    await user.click(screen.getByText(/Технічні назви ознак/))
    expect(within(details).getByText('audit_laplace_rate_365d')).toBeInTheDocument()
  })

  it('не містить заглушок майбутнього часу й заборонених формулювань', () => {
    stubApi()
    renderPage(false)

    expect(screen.queryByText(/Після підключення даних/)).toBeNull()
    expect(screen.queryByText(/86,9/)).toBeNull()
    expect(screen.queryByText(/ще недоступн/)).toBeNull()
    expect(screen.getByText(/не незалежна перевірка моделі/)).toBeInTheDocument()
  })

  it('режими розкриття пояснені з нижньою оцінкою для 50 тис. і відкладеним розкриттям', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText(/нижню оцінку/)).toBeInTheDocument()
    expect(screen.getByText(/постановою № 169/)).toBeInTheDocument()
  })

  it('чесно називає мітку навчання: порушення за моніторингом ДАСУ, а не неконкурентність', () => {
    stubApi()
    renderPage(false)

    expect(
      screen.getByText(/підтверджене порушення за моніторингом Держаудитслужби, а не неконкурентність/),
    ).toBeVisible()
    expect(screen.getByText(/частково відображає відбір Держаудитслужби/)).toBeVisible()
  })

  it('описує область застосування, страти та порядкову природу процентиля й груп', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText(/обов’язковим розкриттям і сумою в діапазоні навчання/)).toBeVisible()
    expect(screen.queryByText(/≈\s?87|87\s%/)).toBeNull()
    expect(screen.getByText(/сегмент A · 50–100 тис\. грн/)).toBeVisible()
    expect(screen.getByText(/між стратами їх порівнювати не можна/)).toBeVisible()
    expect(screen.getAllByText(/Модель розрізняє групи, а не окремі процедури/).length).toBeGreaterThan(0)
    expect(screen.getByText(/Це порядкові ознаки, не ймовірність/)).toBeVisible()
  })

  it('називає обрізані справа мітки 2025 року й відсутність незалежної оцінки', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText(/Мітки 2025 року обрізані справа/)).toBeVisible()
    expect(screen.getByText(/не можна вважати незалежно підтвердженою/)).toBeVisible()
  })

  it('розкриває залежність бала від суми та відсутність валідації дроблення', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText(/Бал залежить від суми закупівлі/)).toBeVisible()
    expect(screen.getByText(/Модель не є детектором дроблення/)).toBeVisible()
    expect(screen.getByText(/сигнали серій потребують окремої перевірки/)).toBeVisible()
  })

  it('не описує бал як шкалу від 0 до 1 і не обіцяє ймовірності', () => {
    stubApi()
    renderPage(false)

    expect(screen.queryByText(/Бал від 0 до 1/)).toBeNull()
    expect(screen.queryByText(/80% імовірності/)).toBeNull()
  })

  it('після входу пояснює, що оцінені лише процедури в області моделі', async () => {
    stubApi()
    renderPage(true)

    expect(await screen.findByText(/лише ті, що лежать в області застосування моделі/)).toBeVisible()
  })

  it('не показує модель і знімок, якщо відбитки артефакта різних публікацій не збігаються', async () => {
    stubApi({ modelHash: 'c'.repeat(64) })
    renderPage(true)

    expect(await screen.findByText(/належать різним публікаціям/)).toBeInTheDocument()
    expect(screen.queryByText('c'.repeat(64))).toBeNull()
    expect(screen.queryByText('Відбиток артефакта')).toBeNull()
  })

  it('порожня база в методиці — «ще не опубліковано», а не аварія', async () => {
    stubApi({ unpublished: true })
    renderPage(true)

    expect(await screen.findByText(/Дані ще не опубліковано/)).toBeInTheDocument()
    expect(screen.queryByText(/зверніться до адміністратора/)).toBeNull()
  })

  it('після входу показує виміряну частку без бала й пояснює знаменник', async () => {
    stubApi({ scoredShare: 0.1234 })
    renderPage(true)

    const text = await screen.findByText(/87,7 % завершених процедур каталогу в гривнях/)
    expect(text).toHaveTextContent('не має модельного бала')
    expect(screen.queryByText(/значна частина сукупності/i)).toBeNull()
  })

  it('без виміряної частки не називає числа', async () => {
    stubApi({ scoredShare: null })
    renderPage(true)

    await screen.findByText('a'.repeat(64))
    expect(screen.getByText(/Значна частина сукупності не має модельного бала/)).toBeVisible()
    expect(screen.queryByText(/\d[\d,]* %\s+завершених/)).toBeNull()
  })

  it('гостю не називає числа, бо покриття стосується конкретної публікації', () => {
    stubApi({ scoredShare: 0.1234 })
    renderPage(false)

    expect(screen.getByText(/Значна частина сукупності не має модельного бала/)).toBeVisible()
    expect(screen.queryByText(/87,7/)).toBeNull()
  })
})
