import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider, type QueryClient } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery, type UserProfile } from '@/features/auth/session'
import { clearAllDrafts } from '@/features/cases/draft-store'
import type { Case } from '@/features/cases/use-cases'
import { resetCsrfToken } from '@/lib/api/csrf'
import { createQueryClient } from '@/lib/query'
import { csrfResponse as csrfOk, failure } from '@/test/api-stub'
import { ReviewPanel } from './review-panel'

const CASE_ID = '00000000-0000-4000-8000-000000000001'
const USER = { id: 'user-a', email: 'a@example.test', onboarding_completed: true, preferences_revision: 0 }

const rubric = {
  version: 'varta-expert-review-v1',
  categories: [
    { code: 'competition', label: 'Конкуренція' },
    { code: 'procedure_splitting', label: 'Можливе дроблення закупівель' },
  ],
  verdicts: [
    { code: 'risk_confirmed', label: 'Ризик підтверджено', rule: 'Потрібні обґрунтування і доказ.' },
    { code: 'risk_not_confirmed', label: 'Ризик не підтверджено', rule: 'Потрібне обґрунтування.' },
    { code: 'insufficient_info', label: 'Недостатньо інформації', rule: 'Поясніть, чого бракує.' },
  ],
  reason_rule: 'Звичайний текст.',
  evidence_rule: 'Посилання або поле знімка.',
  category_note: 'Тема не означає доведене порушення.',
}

function caseItem(overrides: Partial<Case> = {}): Case {
  return { id: CASE_ID, revision: 4, status: 'saved', note: '', ...overrides } as unknown as Case
}

function review(overrides: Record<string, unknown> = {}) {
  return {
    id: '00000000-0000-4000-8000-0000000000aa',
    author_id: USER.id,
    verdict: 'risk_not_confirmed',
    category: 'competition',
    reason: 'Попереднє обґрунтування',
    evidence: [],
    rubric_version: 'varta-expert-review-v1',
    supersedes_id: null,
    expected_revision: 3,
    created_at: '2026-10-01T10:00:00Z',
    dataset_id: 'dataset-1',
    model_id: 'additive_context_audit_history',
    model_artifact_sha256: 'a'.repeat(64),
    label_origin: 'expert_review',
    score_visible: true,
    ...overrides,
  }
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

type Post = { key: string | null; body: Record<string, unknown> }

// Заглушка API: POST фіксується, а відповідь визначає тест; GET історії бачить уже збережені висновки.
function stubApi(options: { reviews?: unknown[]; onPost?: (post: Post) => Response | Promise<Response> } = {}) {
  const state = { reviews: options.reviews ?? [], posts: [] as Post[], reviewReads: 0 }
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = input instanceof Request ? input : new Request(new URL(String(input), 'http://localhost'), init)
    const url = new URL(request.url)
    if (url.pathname === '/api/v1/auth/csrf') {
      return json({ csrf_token: 'synthetic', expires_at: new Date(Date.now() + 600_000).toISOString() })
    }
    if (url.pathname === '/api/v1/reviews/rubric') return json(rubric)
    if (url.pathname === `/api/v1/cases/${CASE_ID}/reviews`) {
      if (request.method === 'GET') {
        state.reviewReads += 1
        return json({ items: state.reviews, next_cursor: null, has_more: false })
      }
      const post = {
        key: request.headers.get('idempotency-key'),
        body: (await request.json()) as Record<string, unknown>,
      }
      state.posts.push(post)
      return options.onPost ? options.onPost(post) : json(review(), 201)
    }
    return json({ code: 'unexpected', message: '', details: [], correlation_id: 'test' }, 500)
  })
  vi.stubGlobal('fetch', fetchMock)
  return state
}

function renderPanel(client: QueryClient = createQueryClient(), item: Case = caseItem()) {
  client.setQueryData(currentUserQuery.queryKey, USER)
  const view = render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ReviewPanel caseItem={item} caseRefreshing={false} />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return { ...view, client }
}

async function fillValid(user: ReturnType<typeof userEvent.setup>, reason = 'Сигнал має пояснення.') {
  await user.click(await screen.findByRole('radio', { name: 'Ризик не підтверджено' }))
  await user.selectOptions(screen.getByLabelText('Тема перевірки'), 'competition')
  await user.type(screen.getByLabelText('Обґрунтування'), reason)
}

beforeEach(() => {
  window.localStorage.clear()
})

afterEach(() => {
  clearAllDrafts()
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('панель висновку', () => {
  it('будує форму зі словника сервера й не називає висновок незалежною валідацією', async () => {
    stubApi()
    renderPanel()

    expect(await screen.findByRole('radio', { name: 'Ризик підтверджено' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Можливе дроблення закупівель' })).toBeInTheDocument()
    expect(screen.getByText(/не є незалежною валідацією моделі/)).toBeInTheDocument()
    expect(screen.getByText(/не юридичне рішення/)).toBeInTheDocument()
  })

  it('не надсилає порожню форму й називає, що виправити', async () => {
    const api = stubApi()
    const user = userEvent.setup()
    renderPanel()

    await user.click(await screen.findByRole('button', { name: 'Зберегти висновок' }))

    expect(await screen.findByText('Оберіть висновок.')).toBeInTheDocument()
    expect(screen.getByText('Додайте обґрунтування.')).toBeInTheDocument()
    expect(api.posts).toHaveLength(0)
  })

  it('для підтвердженого ризику вимагає доказ', async () => {
    const api = stubApi()
    const user = userEvent.setup()
    renderPanel()

    await user.click(await screen.findByRole('radio', { name: 'Ризик підтверджено' }))
    await user.selectOptions(screen.getByLabelText('Тема перевірки'), 'competition')
    await user.type(screen.getByLabelText('Обґрунтування'), 'Причина')
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))

    expect(await screen.findByText(/потрібен хоча б один доказ/)).toBeInTheDocument()
    expect(api.posts).toHaveLength(0)
  })

  it('надсилає ключ ідемпотентності, версію рубрики та ревізію case', async () => {
    const api = stubApi()
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user)
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))

    await waitFor(() => expect(api.posts).toHaveLength(1))
    const [post] = api.posts
    expect(post?.key).toMatch(/^[\x21-\x7e]{1,256}$/)
    expect(post?.body).toMatchObject({
      verdict: 'risk_not_confirmed',
      category: 'competition',
      reason: 'Сигнал має пояснення.',
      evidence: [],
      rubric_version: 'varta-expert-review-v1',
      supersedes_id: null,
      expected_revision: 4,
    })
  })

  it('показує успіх лише після відповіді сервера', async () => {
    let finish!: (response: Response) => void
    stubApi({ onPost: () => new Promise<Response>((resolve) => (finish = resolve)) })
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user)
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))

    expect(await screen.findByRole('button', { name: 'Зберігаємо…' })).toBeDisabled()
    expect(screen.queryByText(/Висновок збережено на сервері/)).toBeNull()

    finish(json(review(), 201))
    expect(await screen.findByText(/Висновок збережено на сервері/)).toBeInTheDocument()
  })

  it('подвійний клік створює один запит', async () => {
    const api = stubApi({ onPost: () => new Promise<Response>(() => undefined) })
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user)
    await user.dblClick(screen.getByRole('button', { name: 'Зберегти висновок' }))

    await waitFor(() => expect(api.posts).toHaveLength(1))
    expect(api.posts).toHaveLength(1)
  })

  it('повтор після збою надсилає той самий ключ, а змінений текст отримує новий', async () => {
    let calls = 0
    const api = stubApi({
      onPost: () => {
        calls += 1
        return calls < 3
          ? json({ code: 'internal_error', message: '', details: [], correlation_id: 'c' }, 500)
          : json(review(), 201)
      },
    })
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user)
    const submit = screen.getByRole('button', { name: 'Зберегти висновок' })
    await user.click(submit)
    await screen.findByText('Не вдалося зберегти. Спробуйте ще раз.')
    await user.click(submit)
    await waitFor(() => expect(api.posts).toHaveLength(2))
    expect(api.posts[1]?.key).toBe(api.posts[0]?.key)

    await user.type(screen.getByLabelText('Обґрунтування'), ' Доповнено.')
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))
    await waitFor(() => expect(api.posts).toHaveLength(3))
    expect(api.posts[2]?.key).not.toBe(api.posts[0]?.key)
  })

  it('при конфлікті ревізій зберігає текст, оновлює дані й не вдає успіх', async () => {
    const api = stubApi({
      onPost: () => json({ code: 'revision_conflict', message: '', details: [], correlation_id: 'c' }, 409),
    })
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user, 'Мій текст')
    const readsBefore = api.reviewReads
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))

    expect(await screen.findByText(/змінено в іншій вкладці чи сеансі/)).toBeInTheDocument()
    expect(screen.getByLabelText('Обґрунтування')).toHaveValue('Мій текст')
    expect(screen.queryByText(/Висновок збережено на сервері/)).toBeNull()
    await waitFor(() => expect(api.reviewReads).toBeGreaterThan(readsBefore))
  })

  it('пояснює відхилення доказів сервером', async () => {
    stubApi({
      onPost: () =>
        json(
          {
            code: 'validation_error',
            message: '',
            details: [{ field: 'body.evidence.0', reason: 'x' }],
            correlation_id: 'c',
          },
          422,
        ),
    })
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user)
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))

    expect(await screen.findByText(/Сервер відхилив докази/)).toBeInTheDocument()
  })

  it('зберігає чернетку при закритті форми й не пише її ні в адресу, ні в localStorage', async () => {
    stubApi()
    const user = userEvent.setup()
    const client = createQueryClient()
    const first = renderPanel(client)

    await fillValid(user, 'Приватна чернетка')
    first.unmount()
    renderPanel(client)

    expect(await screen.findByLabelText('Обґрунтування')).toHaveValue('Приватна чернетка')
    expect(window.localStorage.length).toBe(0)
    expect(window.location.href).not.toContain('Приватна')
  })

  it('чернетка іншого користувача не з’являється у формі після його входу', async () => {
    stubApi()
    const user = userEvent.setup()
    const first = renderPanel()
    await fillValid(user, 'Текст першого користувача')
    first.unmount()

    const client = createQueryClient()
    const other: UserProfile = { ...USER, id: 'user-b' }
    client.setQueryData(currentUserQuery.queryKey, other)
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <ReviewPanel caseItem={caseItem()} caseRefreshing={false} />
        </MemoryRouter>
      </QueryClientProvider>,
    )

    expect(await screen.findByLabelText('Обґрунтування')).toHaveValue('')
  })

  it('виправлення посилається на чинну редакцію й лишає історію', async () => {
    const latest = review({ id: '00000000-0000-4000-8000-0000000000bb', reason: 'Чинне обґрунтування' })
    const api = stubApi({ reviews: [latest] })
    const user = userEvent.setup()
    renderPanel()

    expect(await screen.findByRole('heading', { name: 'Виправити висновок' })).toBeInTheDocument()
    expect(screen.getByLabelText('Обґрунтування')).toHaveValue('Чинне обґрунтування')
    await user.type(screen.getByLabelText('Обґрунтування'), ' (уточнено)')
    await user.click(screen.getByRole('button', { name: 'Зберегти виправлення' }))

    await waitFor(() => expect(api.posts).toHaveLength(1))
    expect(api.posts[0]?.body.supersedes_id).toBe(latest.id)
    expect(api.posts[0]?.body.reason).toBe('Чинне обґрунтування (уточнено)')
    expect(screen.getByRole('heading', { name: 'Історія висновків' })).toBeInTheDocument()
    expect(screen.getByText('Чинна редакція')).toBeInTheDocument()
  })

  it('в історії посилання відкриваються безпечно, а небезпечні схеми не стають посиланнями', async () => {
    stubApi({
      reviews: [
        review({
          evidence: [
            { kind: 'url', reference: 'https://example.org/doc', description: 'Документ' },
            { kind: 'url', reference: 'javascript:alert(1)', description: 'Підозріле' },
            { kind: 'field', reference: '/tender/cpv', description: 'Поле' },
          ],
        }),
      ],
    })
    renderPanel()

    const list = await screen.findByRole('list', { name: 'Докази' })
    const link = within(list).getByRole('link', { name: 'https://example.org/doc' })
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    expect(link).toHaveAttribute('target', '_blank')
    expect(within(list).queryByRole('link', { name: /javascript/ })).toBeNull()
    expect(within(list).getByText('/tender/cpv')).toBeInTheDocument()
  })

  it('не виконує HTML з обґрунтування', async () => {
    stubApi({ reviews: [review({ reason: '<img src=x onerror=alert(1)> текст' })] })
    renderPanel()

    // Поле виправлення теж містить цей текст, тому шукаємо лише в історії.
    const history = (await screen.findByRole('heading', { name: 'Історія висновків' })).parentElement as HTMLElement
    expect(within(history).getByText('<img src=x onerror=alert(1)> текст')).toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()
  })

  it('виправлення без змін не можна надіслати: інакше подвійний клік дублював би редакцію', async () => {
    const api = stubApi({ reviews: [review()] })
    renderPanel()

    expect(await screen.findByRole('button', { name: 'Зберегти виправлення' })).toBeDisabled()
    expect(screen.getByText(/Змін щодо чинної редакції немає/)).toBeInTheDocument()
    expect(api.posts).toHaveLength(0)
  })

  it('поки запит у дорозі, поля заблоковані й набраний текст не губиться', async () => {
    stubApi({ onPost: () => new Promise<Response>(() => undefined) })
    const user = userEvent.setup()
    renderPanel()

    await fillValid(user)
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))

    await screen.findByRole('button', { name: 'Зберігаємо…' })
    expect(screen.getByLabelText('Обґрунтування')).toBeDisabled()
    expect(screen.getByRole('radio', { name: 'Ризик підтверджено' })).toBeDisabled()
  })

  it('застаріла чернетка надсилає свою основу й отримує справжній конфлікт, а повтор іде з актуальною', async () => {
    const api = stubApi({
      onPost: ({ body }) => (body.expected_revision === 5 ? json(review(), 201) : failure('revision_conflict', 409)),
    })
    const user = userEvent.setup()
    const client = createQueryClient()
    const first = renderPanel(client, caseItem({ revision: 4 }))

    await fillValid(user, 'Текст зі старої ревізії')
    first.unmount()
    // Тим часом case змінили в іншій вкладці: кеш уже містить ревізію 5.
    renderPanel(client, caseItem({ revision: 5 }))
    await user.click(await screen.findByRole('button', { name: 'Зберегти висновок' }))

    expect(await screen.findByText(/змінено в іншій вкладці чи сеансі/)).toBeInTheDocument()
    expect(api.posts[0]?.body.expected_revision).toBe(4)
    expect(screen.getByLabelText('Обґрунтування')).toHaveValue('Текст зі старої ревізії')

    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))
    await waitFor(() => expect(api.posts).toHaveLength(2))
    expect(api.posts[1]?.body.expected_revision).toBe(5)
  })

  it('повтор після втраченої відповіді з новим монтуванням надсилає той самий ключ', async () => {
    const api = stubApi({ onPost: () => new Promise<Response>(() => undefined) })
    const user = userEvent.setup()
    const client = createQueryClient()
    const first = renderPanel(client)

    await fillValid(user)
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))
    await waitFor(() => expect(api.posts).toHaveLength(1))
    first.unmount()

    renderPanel(client)
    await user.click(await screen.findByRole('button', { name: 'Зберегти висновок' }))
    await waitFor(() => expect(api.posts).toHaveLength(2))
    expect(api.posts[1]?.key).toBe(api.posts[0]?.key)
  })

  it('після успіху видаляється лише надіслана чернетка, а не пізніші правки', async () => {
    let finish!: (response: Response) => void
    stubApi({ onPost: () => new Promise<Response>((resolve) => (finish = resolve)) })
    const user = userEvent.setup()
    const client = createQueryClient()
    const first = renderPanel(client)

    await fillValid(user, 'Надіслано')
    await user.click(screen.getByRole('button', { name: 'Зберегти висновок' }))
    await screen.findByRole('button', { name: 'Зберігаємо…' })
    first.unmount()

    // Форму відкрили знову, поки відповідь ще не прийшла, і дописали текст.
    renderPanel(client)
    const reason = await screen.findByLabelText('Обґрунтування')
    await waitFor(() => expect(reason).toBeEnabled())
    await user.type(reason, ' + нове')
    finish(json(review(), 201))

    await waitFor(() => expect(screen.getByLabelText('Обґрунтування')).toHaveValue('Надіслано + нове'))
  })

  it('тема зі старого запису поза рубрикою не переноситься у форму виправлення', async () => {
    stubApi({ reviews: [review({ category: 'procedure' })] })
    renderPanel()

    expect(await screen.findByLabelText('Тема перевірки')).toHaveValue('')
  })

  it('чернетка, що збіглася з чинною редакцією, не блокує закриття сторінки', async () => {
    stubApi({ reviews: [review()] })
    const user = userEvent.setup()
    renderPanel()

    const reason = await screen.findByLabelText('Обґрунтування')
    await user.type(reason, 'x')
    await user.type(reason, '{Backspace}')

    await waitFor(() => expect(screen.queryByText(/Незбережена чернетка/)).toBeNull())
  })

  it('помилка наступної сторінки історії не прибирає форму й завантажені записи', async () => {
    let calls = 0
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const request = new Request(
          new URL(String(input instanceof Request ? input.url : input), 'http://localhost'),
          init,
        )
        const url = new URL(request.url)
        if (url.pathname === '/api/v1/auth/csrf') return csrfOk()
        if (url.pathname === '/api/v1/reviews/rubric') return json(rubric)
        calls += 1
        return url.searchParams.get('cursor')
          ? failure('internal_error', 500)
          : json({ items: [review()], next_cursor: 'next', has_more: true })
      }),
    )
    const user = userEvent.setup()
    renderPanel()

    await user.click(await screen.findByRole('button', { name: 'Показати ще' }))

    expect(await screen.findByText(/Не вдалося оновити історію/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Виправити висновок' })).toBeInTheDocument()
    expect(screen.getByText('Чинна редакція')).toBeInTheDocument()
    expect(calls).toBeGreaterThan(1)
  })
})
