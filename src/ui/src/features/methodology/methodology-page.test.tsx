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

function renderPage(signedIn: boolean, entry = '/methodology') {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, signedIn ? OWNER : null)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[entry]}>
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
  it('основна частина пояснює мету, джерело даних і принцип простими словами', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByRole('heading', { name: 'Що таке Varta і як вона працює' })).toBeVisible()
    expect(screen.getByText(/Дані беруться з відкритої системи Prozorro/)).toBeVisible()
    expect(screen.getByText(/наскільки процедура схожа на ті, де аудитори Держаудитслужби/)).toBeVisible()
    expect(screen.getByText(/не вирок і не ймовірність порушення/)).toBeVisible()
    expect(screen.getByText(/скасованих і тих, що не відбулися, немає/)).toBeVisible()
  })

  it('основна частина не містить жаргону, довгих тире й пробілу перед відсотком', () => {
    stubApi({ scoredShare: 0.1234 })
    renderPage(false)

    const sections = [/Що таке Varta і як вона працює/, /Чого Varta не робить/].map(
      (name) => screen.getByRole('heading', { name }).parentElement,
    )
    for (const section of sections) {
      const text = section?.textContent ?? ''
      expect(text.length).toBeGreaterThan(200)
      expect(text).not.toMatch(/страт|процентил|згладжен|навчальн|логарифм|сегмент/i)
      expect(text).not.toContain('\u2014')
      expect(text).not.toMatch(/\d\s%/)
    }
  })

  it('пояснює, чого Varta не робить: не доводить, не оцінює дрібні суми, залежить від суми', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText('Не доводить порушення.')).toBeVisible()
    expect(screen.getByText('Модель не оцінює суми до 99 550 грн.')).toBeVisible()
    expect(screen.getAllByText(/черга за предметними індикаторами/).length).toBeGreaterThan(0)
    expect(screen.getByText('Залежить від суми.')).toBeVisible()
    expect(screen.getByText(/До 50 тис\. грн оприлюднення добровільне/)).toBeVisible()
  })

  it('пояснює групи A, B і C як порядкові, а не як відсоток ризику', () => {
    stubApi()
    renderPage(false)

    expect(screen.getByText('Група A')).toBeVisible()
    expect(screen.getByText(/верхній 1% своєї групи схожих закупівель/)).toBeVisible()
    expect(screen.getByText(/ще 4%, разом із групою A до верхніх 5%/)).toBeVisible()
    expect(screen.getByText('Група C')).toBeVisible()
    expect(screen.getByText(/Вони не є відсотком ризику/)).toBeVisible()
  })

  it('технічний блок за замовчуванням згорнутий, має якір і відкривається з клавіатури', async () => {
    stubApi()
    const user = userEvent.setup()
    renderPage(false)

    const heading = screen.getByRole('heading', { name: 'Архітектура оцінки та алгоритми' })
    const details = heading.closest('details') as HTMLElement
    expect(details).toHaveAttribute('id', 'architecture')
    expect(details).not.toHaveAttribute('open')
    expect(screen.getByRole('link', { name: 'Архітектура оцінки та алгоритми' })).toHaveAttribute(
      'href',
      '/methodology#architecture',
    )
    await user.click(heading)
    expect(details).toHaveAttribute('open')
  })

  it('відкриває технічний блок, якщо в адресі є якір', () => {
    stubApi()
    renderPage(false, '/methodology#architecture')

    const details = screen.getByRole('heading', { name: 'Архітектура оцінки та алгоритми' }).closest('details')
    expect(details).toHaveAttribute('open')
  })

  it('технічний блок наводить точні параметри моделі, підтримку, метрики й обмеження', () => {
    stubApi()
    renderPage(false, '/methodology#architecture')

    expect(screen.getByText(/L2-регуляризована логістична регресія \(параметр C = 0,01/)).toBeVisible()
    expect(screen.getByText(/на 26 ознаках набору\s+v4/)).toBeVisible()
    expect(screen.getByText(/\[99\s550; 104\s904\s000\] грн/)).toBeVisible()
    expect(screen.getByText(/p1 і p99 вартості мічених\s+навчальних рядків/)).toBeVisible()
    expect(screen.getByText('0,7149')).toBeVisible()
    expect(screen.getByText('0,7004')).toBeVisible()
    expect(screen.getByText('0,6927 (95% ДІ 0,657-0,729)')).toBeVisible()
    expect(screen.getByText(/2\s358\s+мічених рядків/)).toBeVisible()
    expect(screen.getByText(/Страта: неконкурентні процедури/)).toBeVisible()
    expect(screen.getByText('log_amount')).toBeVisible()
    expect(screen.getByText('−0,447')).toBeVisible()
    expect(screen.getByText(/Топ нестабільний при бутстреп-перенавчанні/)).toBeVisible()
    expect(screen.getByText(/Блокуючі критерії приймання не пройдено/)).toBeVisible()
  })

  it('технічний блок називає джерело CSV, мітку навчання і обрізані справа мітки 2025 року', () => {
    stubApi()
    renderPage(false, '/methodology#architecture')

    expect(screen.getByText(/опублікованого на Kaggle/)).toBeVisible()
    expect(screen.getByText(/а не неконкурентність як така/)).toBeVisible()
    expect(screen.getByText(/частково відтворює відбір ДАСУ/)).toBeVisible()
    expect(screen.getByText(/Мітки 2025 року обрізані справа/)).toBeVisible()
    expect(screen.getByText(/не можна\s+вважати незалежно підтвердженою/)).toBeVisible()
  })

  it('технічний блок розкриває режими розкриття, формулу й межі інтерпретації', () => {
    stubApi()
    renderPage(false, '/methodology#architecture')

    expect(screen.getByText(/нижню оцінку/)).toBeVisible()
    expect(screen.getByText(/постановою № 169/)).toBeVisible()
    expect(screen.getByText(/не до\s+кожного внеску/)).toBeVisible()
    expect(screen.getByText(/не незалежна\s+перевірка моделі/)).toBeVisible()
  })

  it('таблиці технічного блоку лежать у контейнері з горизонтальним прокручуванням', () => {
    stubApi()
    renderPage(false, '/methodology#architecture')

    const tables = screen.getAllByRole('table')
    expect(tables.length).toBeGreaterThan(0)
    for (const table of tables) {
      expect(table.parentElement).toHaveClass('overflow-x-auto')
    }
  })

  it('гостю показує статичний текст і не звертається до закритих ендпоінтів', async () => {
    const paths = stubApi()
    renderPage(false)

    expect(screen.getByRole('heading', { name: 'Чого Varta не робить і як читати групи' })).toBeInTheDocument()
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

  it('не містить заглушок майбутнього часу й не обіцяє ймовірності', () => {
    stubApi()
    renderPage(false)

    expect(screen.queryByText(/Після підключення даних/)).toBeNull()
    expect(screen.queryByText(/86,9/)).toBeNull()
    expect(screen.queryByText(/ще недоступн/)).toBeNull()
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

  it('порожня база в методиці: «ще не опубліковано», а не аварія', async () => {
    stubApi({ unpublished: true })
    renderPage(true)

    expect(await screen.findByText(/Дані ще не опубліковано/)).toBeInTheDocument()
    expect(screen.queryByText(/зверніться до адміністратора/)).toBeNull()
  })

  it('після входу показує виміряну частку без бала без пробілу перед відсотком', async () => {
    stubApi({ scoredShare: 0.1234 })
    renderPage(true)

    const text = await screen.findByText(/87,7% завершених закупівель у гривнях/)
    expect(text).toHaveTextContent('не має оцінки')
    expect(screen.queryByText(/значна частина закупівель/i)).toBeNull()
  })

  it('без виміряної частки не називає числа', async () => {
    stubApi({ scoredShare: null })
    renderPage(true)

    await screen.findByText('a'.repeat(64))
    expect(screen.getByText(/Значна частина закупівель не має оцінки/)).toBeVisible()
    expect(screen.queryByText(/\d[\d,]*%\s+завершених/)).toBeNull()
  })

  it('гостю не називає числа, бо покриття стосується конкретної публікації', () => {
    stubApi({ scoredShare: 0.1234 })
    renderPage(false)

    expect(screen.getByText(/Значна частина закупівель не має оцінки/)).toBeVisible()
    expect(screen.queryByText(/87,7/)).toBeNull()
  })
})
