import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { currentUserQuery, type UserProfile } from '@/features/auth/session'
import { resetCsrfToken } from '@/lib/api/csrf'
import { createQueryClient } from '@/lib/query'
import { startNewSession } from '@/lib/session-epoch'
import { OWNER, csrfResponse, failure, json, makeCase, requestOf } from '@/test/api-stub'
import { clearAllDrafts } from './draft-store'
import { TenderWorkspace, TenderWorkspaceEntry } from './case-workspace'

const rubric = {
  version: 'varta-expert-review-v1',
  categories: [{ code: 'competition', label: 'Конкуренція' }],
  verdicts: [{ code: 'risk_not_confirmed', label: 'Ризик не підтверджено', rule: 'Потрібне обґрунтування.' }],
  reason_rule: 'Звичайний текст.',
  evidence_rule: 'Посилання або поле знімка.',
  category_note: 'Тема не означає доведене порушення.',
}

type Recorded = { method: string; url: URL; key: string | null; body: Record<string, unknown> | null }

function stubServer(options: {
  existing?: unknown | null
  onPost?: (call: Recorded) => Response | Promise<Response>
  onPatch?: (call: Recorded) => Response | Promise<Response>
}) {
  const server = { current: options.existing ?? null, calls: [] as Recorded[], lookups: 0 }
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const request = requestOf(input, init)
      const url = new URL(request.url)
      if (url.pathname === '/api/v1/auth/csrf') return csrfResponse()
      if (url.pathname === '/api/v1/reviews/rubric') return json(rubric)
      if (url.pathname.endsWith('/reviews')) return json({ items: [], next_cursor: null, has_more: false })
      const call: Recorded = {
        method: request.method,
        url,
        key: request.headers.get('idempotency-key'),
        body: request.method === 'GET' ? null : ((await request.json()) as Record<string, unknown>),
      }
      if (url.pathname === '/api/v1/cases' && request.method === 'GET') {
        server.lookups += 1
        return json({ items: server.current ? [server.current] : [], next_cursor: null, has_more: false })
      }
      server.calls.push(call)
      if (request.method === 'POST') return options.onPost ? await options.onPost(call) : json(makeCase(), 201)
      if (request.method === 'PATCH')
        return options.onPatch ? await options.onPatch(call) : json(makeCase({ revision: 1 }))
      return failure('unexpected', 500)
    }),
  )
  return server
}

function renderInRouter(node: React.ReactNode) {
  const client = createQueryClient()
  client.setQueryData(currentUserQuery.queryKey, OWNER)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  )
  return client
}

afterEach(() => {
  clearAllDrafts()
  resetCsrfToken()
  vi.unstubAllGlobals()
})

describe('перевірка в картці процедури', () => {
  it('шукає власну перевірку за процедурою й публікацією одним запитом з лімітом 1', async () => {
    const server = stubServer({ existing: makeCase() })
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await screen.findByRole('heading', { name: 'Робочий стан' })
    expect(server.lookups).toBe(1)
  })

  it('пропонує почати перевірку, коли її немає, і подвійний клік створює один запис з ключем', async () => {
    let finish!: (response: Response) => void
    const server = stubServer({ onPost: () => new Promise<Response>((resolve) => (finish = resolve)) })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.dblClick(await screen.findByRole('button', { name: 'Почати перевірку' }))

    await waitFor(() => expect(server.calls).toHaveLength(1))
    expect(server.calls[0]?.key).toMatch(/^[!-~]{1,256}$/)
    expect(server.calls[0]?.body).toEqual({ tender_id: 'tender-1', dataset_id: 'dataset-1' })
    expect(screen.queryByRole('heading', { name: 'Робочий стан' })).toBeNull()
    finish(json(makeCase(), 201))
  })

  it('після створення показує робочий стан з даними відповіді сервера', async () => {
    const server = stubServer({ onPost: () => json(makeCase({ note: 'з сервера' }), 201) })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.click(await screen.findByRole('button', { name: 'Почати перевірку' }))

    expect(await screen.findByRole('heading', { name: 'Робочий стан' })).toBeInTheDocument()
    expect(screen.getByLabelText('Приватна нотатка')).toHaveValue('з сервера')
    expect(server.calls).toHaveLength(1)
  })

  it('коли перевірка вже існує (case_exists), підтягує її замість повторного створення', async () => {
    const server = stubServer({
      onPost: () => {
        // Перевірку встигли створити в іншій вкладці: повторне читання знайде її.
        server.current = makeCase()
        return failure('case_exists', 409)
      },
    })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.click(await screen.findByRole('button', { name: 'Почати перевірку' }))

    expect(await screen.findByRole('heading', { name: 'Робочий стан' })).toBeInTheDocument()
    expect(server.calls.filter((call) => call.method === 'POST')).toHaveLength(1)
  })

  it('на вузькому екрані веде на сторінку перевірки', async () => {
    stubServer({ existing: makeCase({ status: 'in_progress' }) })
    renderInRouter(<TenderWorkspaceEntry tenderId="tender-1" datasetId="dataset-1" />)

    const link = await screen.findByRole('link', { name: 'Відкрити перевірку' })
    expect(link).toHaveAttribute('href', '/cases/00000000-0000-4000-8000-000000000001')
    expect(screen.getByText('У роботі')).toBeInTheDocument()
  })
})

describe('статус і нотатка', () => {
  it('надсилає лише змінені поля з ревізією й показує успіх після відповіді', async () => {
    const server = stubServer({ existing: makeCase({ revision: 2 }) })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.type(await screen.findByLabelText('Приватна нотатка'), 'Перевірити договір')
    expect(screen.queryByText(/Збережено на сервері/)).toBeNull()
    await user.click(screen.getByRole('button', { name: 'Зберегти стан і нотатку' }))

    expect(await screen.findByText(/Збережено на сервері/)).toBeInTheDocument()
    const patch = server.calls.find((call) => call.method === 'PATCH')
    expect(patch?.body).toEqual({ expected_revision: 2, note: 'Перевірити договір' })
    expect(patch?.url.search).toBe('')
  })

  it('кнопка вимкнена, поки немає змін', async () => {
    stubServer({ existing: makeCase() })
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    expect(await screen.findByRole('button', { name: 'Зберегти стан і нотатку' })).toBeDisabled()
  })

  it('при конфлікті редакцій лишає нотатку у формі й повідомляє про зміну', async () => {
    const server = stubServer({
      existing: makeCase({ revision: 2 }),
      onPatch: () => json({ code: 'revision_conflict', message: '', details: [], correlation_id: 'c' }, 409),
    })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.type(await screen.findByLabelText('Приватна нотатка'), 'Моя нотатка')
    const lookupsBefore = server.lookups
    await user.click(screen.getByRole('button', { name: 'Зберегти стан і нотатку' }))

    expect(await screen.findByText(/змінено в іншій вкладці чи сеансі/)).toBeInTheDocument()
    expect(screen.getByLabelText('Приватна нотатка')).toHaveValue('Моя нотатка')
    expect(screen.queryByText(/Збережено на сервері/)).toBeNull()
    await waitFor(() => expect(server.lookups).toBeGreaterThan(lookupsBefore))
  })

  it('нотатка не потрапляє в адресу сторінки', async () => {
    stubServer({ existing: makeCase() })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.type(await screen.findByLabelText('Приватна нотатка'), 'секретна нотатка')

    expect(window.location.href).not.toContain('секретна')
    expect(window.localStorage.length).toBe(0)
  })

  it('після конфлікту не скасовує чужу зміну статусу: чернетка тримає лише змінену нотатку', async () => {
    let patches = 0
    const server = stubServer({
      existing: makeCase({ revision: 2, status: 'in_progress' }),
      onPatch: () => {
        patches += 1
        if (patches > 1) return json(makeCase({ revision: 4, status: 'completed' }))
        server.current = makeCase({ revision: 3, status: 'completed' })
        return failure('revision_conflict', 409)
      },
    })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.type(await screen.findByLabelText('Приватна нотатка'), 'Моя нотатка')
    await user.click(screen.getByRole('button', { name: 'Зберегти стан і нотатку' }))
    await screen.findByText(/змінено в іншій вкладці чи сеансі/)
    await waitFor(() => expect(screen.getByLabelText('Статус роботи')).toHaveValue('completed'))

    await user.click(screen.getByRole('button', { name: 'Зберегти стан і нотатку' }))
    await waitFor(() => expect(server.calls.filter((call) => call.method === 'PATCH')).toHaveLength(2))
    const second = server.calls.filter((call) => call.method === 'PATCH')[1]
    expect(second?.body).toEqual({ expected_revision: 3, note: 'Моя нотатка' })
  })

  it('застаріла чернетка нотатки надсилає свою ревізію й отримує справжній конфлікт', async () => {
    const server = stubServer({
      existing: makeCase({ revision: 2 }),
      onPatch: () => failure('revision_conflict', 409),
    })
    const user = userEvent.setup()
    const client = renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.type(await screen.findByLabelText('Приватна нотатка'), 'Чернетка')
    // Case змінили деінде: у кеші вже ревізія 5, але чернетка почалась від 2.
    server.current = makeCase({ revision: 5, note: 'чужа нотатка' })
    await client.invalidateQueries({ queryKey: ['cases', 'tender'] })
    await waitFor(() => expect(screen.getByLabelText('Приватна нотатка')).toHaveValue('Чернетка'))
    await user.click(screen.getByRole('button', { name: 'Зберегти стан і нотатку' }))

    await screen.findByText(/змінено в іншій вкладці чи сеансі/)
    expect(server.calls.find((call) => call.method === 'PATCH')?.body).toEqual({
      expected_revision: 2,
      note: 'Чернетка',
    })
    expect(screen.getByText('чужа нотатка')).toBeInTheDocument()
  })

  it('поки запит у дорозі, нотатка заблокована', async () => {
    stubServer({ existing: makeCase(), onPatch: () => new Promise<Response>(() => undefined) })
    const user = userEvent.setup()
    renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.type(await screen.findByLabelText('Приватна нотатка'), 'Текст')
    await user.click(screen.getByRole('button', { name: 'Зберегти стан і нотатку' }))

    await screen.findByRole('button', { name: 'Зберігаємо…' })
    expect(screen.getByLabelText('Приватна нотатка')).toBeDisabled()
  })

  it('пізня відповідь першого користувача після виходу й входу другого не потрапляє в кеш', async () => {
    let finish!: (response: Response) => void
    stubServer({ onPost: () => new Promise<Response>((resolve) => (finish = resolve)) })
    const user = userEvent.setup()
    const client = renderInRouter(<TenderWorkspace tenderId="tender-1" datasetId="dataset-1" />)

    await user.click(await screen.findByRole('button', { name: 'Почати перевірку' }))
    await waitFor(() => expect(finish).toBeDefined())

    // Користувач A вийшов, B увійшов; відповідь на запит A ще в дорозі.
    startNewSession()
    client.clear()
    const second: UserProfile = { ...OWNER, id: 'user-b' }
    client.setQueryData(currentUserQuery.queryKey, second)
    finish(json(makeCase({ note: 'приватна нотатка A' }), 201))
    await new Promise((resolve) => setTimeout(resolve, 50))

    expect(client.getQueryData(['cases', 'detail', makeCase().id])).toBeUndefined()
    // Бічна панель друге читання робить уже для B: вона не повинна містити case A.
    expect(client.getQueryData(['cases', 'tender', 'tender-1', 'dataset-1'])).not.toMatchObject({
      note: 'приватна нотатка A',
    })
  })
})
