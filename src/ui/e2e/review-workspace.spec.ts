import AxeBuilder from '@axe-core/playwright'
import { expect, test, type BrowserContext, type Page, type Route } from '@playwright/test'

// Синтетичний сервер із власниками: перевіряє, що інтерфейс не змішує дані двох користувачів.
const TENDER = '00000000000000000000000000000001'
const DATASET = 'synthetic-dataset'
const sha = 'a'.repeat(64)
const instant = '2026-10-01T00:00:00Z'
const coverage = { observed: 1000, eligible: 1000, unit: 'procedures', status: 'complete', reason: null }
const meta = {
  dataset_id: DATASET,
  model_id: 'additive_context_audit_history',
  model_artifact_sha256: sha,
  reference_id: 'reference-1',
  reference_n: 1000,
  period: { from: '2022-01-01', to: '2025-12-31', date_field: 'regime_date', timezone: 'Europe/Kyiv' },
  built_at: instant,
  source_time: { observed_at: instant, as_of: null, source: 'prozorro', unknown_reason: null },
  coverage,
  demo: false,
}
const tender = {
  id: TENDER,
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
    contributions: [],
  },
  unavailable_reason: null,
}
const rubric = {
  version: 'varta-expert-review-v1',
  categories: [
    { code: 'competition', label: 'Конкуренція' },
    { code: 'procedure_splitting', label: 'Можливе дроблення закупівель' },
    { code: 'supplier_concentration', label: 'Концентрація постачальників' },
    { code: 'other', label: 'Інше' },
  ],
  verdicts: [
    { code: 'risk_confirmed', label: 'Ризик підтверджено', rule: 'Потрібні обґрунтування і хоча б один доказ.' },
    { code: 'risk_not_confirmed', label: 'Ризик не підтверджено', rule: 'Потрібне обґрунтування.' },
    { code: 'insufficient_info', label: 'Недостатньо інформації', rule: 'Поясніть, чого бракує.' },
  ],
  reason_rule: 'Звичайний текст, до 5000 символів.',
  evidence_rule: 'Посилання http(s) або шлях до поля знімка.',
  category_note: 'Тема не означає доведене порушення.',
}

type Owner = 'a' | 'b'
type StoredCase = { owner: Owner; item: Record<string, unknown> & { id: string; revision: number } }
type StoredReview = { owner: Owner; caseId: string; item: Record<string, unknown> & { id: string } }

const profiles: Record<
  Owner,
  { id: string; email: string; onboarding_completed: boolean; preferences_revision: number }
> = {
  a: { id: 'user-a', email: 'a@example.test', onboarding_completed: true, preferences_revision: 1 },
  b: { id: 'user-b', email: 'b@example.test', onboarding_completed: true, preferences_revision: 1 },
}

function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })
}

function failure(route: Route, code: string, status: number) {
  return json(route, { code, message: '', details: [], correlation_id: 'e2e' }, status)
}

async function installServer(context: BrowserContext, initial: Owner | null = 'a') {
  const server = {
    session: initial as Owner | null,
    pendingLogin: null as Owner | null,
    cases: [] as StoredCase[],
    reviews: [] as StoredReview[],
    keys: new Map<string, unknown>(),
    posts: { cases: 0, reviews: 0 },
  }
  await context.route('**/api/v1/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace('/api/v1', '')
    const method = request.method()
    const owner = server.session

    if (path === '/auth/csrf') {
      return json(route, { csrf_token: 'e2e', expires_at: new Date(Date.now() + 600_000).toISOString() })
    }
    if (path === '/auth/email/start') {
      const { email } = request.postDataJSON() as { email: string }
      server.pendingLogin = email.startsWith('b@') ? 'b' : 'a'
      return json(
        route,
        { challenge_id: '00000000-0000-4000-8000-0000000000c1', expires_at: instant, retry_after_seconds: 1 },
        202,
      )
    }
    if (path === '/auth/email/verify') {
      server.session = server.pendingLogin
      return json(route, { user: { id: 'x' }, onboarding_completed: true })
    }
    if (path === '/auth/logout') {
      server.session = null
      return route.fulfill({ status: 204 })
    }
    if (path === '/me') return owner ? json(route, profiles[owner]) : failure(route, 'session_required', 401)
    if (!owner) return failure(route, 'session_required', 401)

    if (path === `/tenders/${TENDER}`) return json(route, { data: tender, meta })
    if (path === `/tenders/${TENDER}/explanation`) return json(route, { data: explanation, meta })
    if (path.endsWith('/monitorings') || path.endsWith('/related')) {
      return json(route, { items: [], dataset_id: DATASET, has_more: false, next_cursor: null, meta })
    }
    if (path === '/reviews/rubric') return json(route, rubric)

    const own = server.cases.filter((entry) => entry.owner === owner)
    if (path === '/cases' && method === 'GET') {
      const tenderId = url.searchParams.get('tender_id')
      const datasetId = url.searchParams.get('dataset_id')
      const items = own
        .map((entry) => entry.item)
        .filter((item) => (tenderId ? item.tender_id === tenderId && item.dataset_id === datasetId : true))
      return json(route, { items, next_cursor: null, has_more: false })
    }
    if (path === '/cases' && method === 'POST') {
      const key = request.headers()['idempotency-key']
      const body = request.postDataJSON() as { tender_id: string; dataset_id: string }
      server.posts.cases += 1
      const replay = server.keys.get(`${owner}:cases:${key}`)
      if (replay) return json(route, replay, 201)
      if (own.some((entry) => entry.item.tender_id === body.tender_id)) return failure(route, 'case_exists', 409)
      const item = {
        id: `00000000-0000-4000-8000-00000000c${server.cases.length + 1}`,
        tender_id: body.tender_id,
        dataset_id: body.dataset_id,
        status: 'saved',
        note: '',
        revision: 0,
        updated_at: instant,
        evidence_snapshot: {
          tender_code: 'SYNTH-1',
          score: tender.score,
          model_id: meta.model_id,
          model_artifact_sha256: sha,
          artifact: { tender, explanation },
        },
      }
      server.cases.push({ owner, item })
      server.keys.set(`${owner}:cases:${key}`, item)
      return json(route, item, 201)
    }

    const caseMatch = /^\/cases\/([^/]+)(\/reviews)?$/.exec(path)
    if (caseMatch) {
      const stored = own.find((entry) => entry.item.id === caseMatch[1])
      if (!stored) return failure(route, 'resource_not_found', 404)
      const item = stored.item
      if (!caseMatch[2] && method === 'GET') return json(route, item)
      if (!caseMatch[2] && method === 'PATCH') {
        const body = request.postDataJSON() as { expected_revision: number; note?: string; status?: string }
        if (body.expected_revision !== item.revision) return failure(route, 'revision_conflict', 409)
        Object.assign(item, {
          note: body.note ?? item.note,
          status: body.status ?? item.status,
          revision: item.revision + 1,
        })
        return json(route, item)
      }
      if (caseMatch[2] && method === 'GET') {
        const items = server.reviews
          .filter((entry) => entry.owner === owner && entry.caseId === item.id)
          .map((entry) => entry.item)
          .reverse()
        return json(route, { items, next_cursor: null, has_more: false })
      }
      if (caseMatch[2] && method === 'POST') {
        const key = request.headers()['idempotency-key']
        const body = request.postDataJSON() as Record<string, unknown> & { expected_revision: number }
        server.posts.reviews += 1
        const replay = server.keys.get(`${owner}:reviews:${key}`)
        if (replay) return json(route, replay, 201)
        if (body.expected_revision !== item.revision) return failure(route, 'revision_conflict', 409)
        const review = {
          ...body,
          id: `00000000-0000-4000-8000-0000000000${10 + server.reviews.length}`,
          author_id: profiles[owner].id,
          created_at: instant,
          dataset_id: item.dataset_id,
          model_id: meta.model_id,
          model_artifact_sha256: sha,
          label_origin: 'expert_review',
          score_visible: true,
        }
        server.reviews.push({ owner, caseId: item.id, item: review })
        item.revision += 1
        server.keys.set(`${owner}:reviews:${key}`, review)
        return json(route, review, 201)
      }
    }
    return failure(route, 'not_found', 404)
  })
  return server
}

async function signIn(page: Page, email: string) {
  await page.getByLabel('Електронна пошта').fill(email)
  await page.getByRole('button', { name: 'Надіслати код' }).click()
  await page.getByLabel('Код із листа').fill('123456')
  await page.getByRole('button', { name: 'Увійти' }).click()
}

test('два користувачі: власні перевірки, чернетка після простроченої сесії та ізоляція даних', async ({
  page,
  context,
}) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)

  // Початок перевірки: подвійний клік створює один запис.
  const aside = page.getByRole('complementary', { name: 'Висновок експерта' })
  await aside.getByRole('button', { name: 'Почати перевірку' }).dblclick()
  await expect(aside.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()
  expect(server.cases).toHaveLength(1)

  // Нотатка й статус зберігаються лише після відповіді сервера.
  await aside.getByLabel('Статус роботи').selectOption('in_progress')
  await aside.getByLabel('Приватна нотатка').fill('Запитати договір у замовника')
  await aside.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(aside.getByText(/Збережено на сервері/)).toBeVisible()

  // Висновок.
  await aside.getByRole('radio', { name: 'Ризик не підтверджено' }).check()
  await aside.getByLabel('Тема перевірки').selectOption('competition')
  await aside.getByLabel('Обґрунтування').fill('Сума нижча за поріг, ознак дроблення немає.')
  await aside.getByRole('button', { name: 'Зберегти висновок' }).dblclick()
  await expect(aside.getByText(/Висновок збережено на сервері/)).toBeVisible()
  expect(server.posts.reviews).toBe(1)
  await expect(aside.getByText('Чинна редакція')).toBeVisible()

  // Перезавантаження: усе збереглося на сервері.
  await page.reload()
  await expect(aside.getByLabel('Приватна нотатка')).toHaveValue('Запитати договір у замовника')
  await expect(aside.getByRole('heading', { name: 'Виправити висновок' })).toBeVisible()

  // Прострочена сесія: виправлення не губиться при поверненні.
  await aside.getByLabel('Обґрунтування').fill('Виправлено: потрібна додаткова перевірка джерел.')
  server.session = null
  await aside.getByRole('button', { name: 'Зберегти виправлення' }).click()
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await signIn(page, 'a@example.test')
  await expect(page).toHaveURL(new RegExp(`/tenders/${TENDER}$`))
  await expect(aside.getByLabel('Обґрунтування')).toHaveValue('Виправлено: потрібна додаткова перевірка джерел.')
  await aside.getByRole('button', { name: 'Зберегти виправлення' }).click()
  await expect(aside.getByText(/Висновок збережено на сервері/)).toBeVisible()
  expect(server.reviews.filter((entry) => entry.owner === 'a')).toHaveLength(2)

  // Вихід і вхід другого користувача: нічого з даних першого.
  await page.getByRole('button', { name: 'Вийти' }).click()
  await expect(page).toHaveURL(/\/login/)
  await signIn(page, 'b@example.test')
  await page.goto('/cases')
  await expect(page.getByText('Перевірок поки немає')).toBeVisible()
  await expect(page.getByText('Синтетична закупівля')).toHaveCount(0)

  const foreign = server.cases[0]?.item.id
  await page.goto(`/cases/${foreign}`)
  await expect(page.getByText('Перевірку не знайдено')).toBeVisible()
  await expect(page.getByText('Запитати договір')).toHaveCount(0)

  await page.goto(`/tenders/${TENDER}`)
  await expect(aside.getByRole('button', { name: 'Почати перевірку' })).toBeVisible()
  await expect(page.getByText('Виправлено: потрібна')).toHaveCount(0)
})

test('конфлікт редакцій у двох вкладках не губить текст і дозволяє повторити', async ({ page, context }) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)
  const first = page.getByRole('complementary', { name: 'Висновок експерта' })
  await first.getByRole('button', { name: 'Почати перевірку' }).click()
  await expect(first.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()

  const other = await context.newPage()
  await other.goto(`/tenders/${TENDER}`)
  const second = other.getByRole('complementary', { name: 'Висновок експерта' })
  await second.getByLabel('Приватна нотатка').fill('Нотатка з другої вкладки')
  await second.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(second.getByText(/Збережено на сервері/)).toBeVisible()

  await first.getByLabel('Приватна нотатка').fill('Нотатка з першої вкладки')
  await first.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(first.getByText(/змінено в іншій вкладці чи сеансі/)).toBeVisible()
  await expect(first.getByLabel('Приватна нотатка')).toHaveValue('Нотатка з першої вкладки')

  // Після оновлення ревізії той самий текст зберігається.
  await first.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(first.getByText(/Збережено на сервері/)).toBeVisible()
  expect(server.cases[0]?.item.note).toBe('Нотатка з першої вкладки')
})

test('сторінка перевірки на 360 px: без горизонтального прокручування й без порушень доступності', async ({
  page,
  context,
}) => {
  await installServer(context)
  await page.setViewportSize({ width: 360, height: 800 })
  await page.goto(`/tenders/${TENDER}`)

  // На вузькому екрані форма відкривається окремою сторінкою.
  await page.getByRole('button', { name: 'Почати перевірку' }).click()
  await page.getByRole('link', { name: 'Відкрити перевірку' }).click()
  await expect(page).toHaveURL(/\/cases\/[^/]+$/)
  await expect(page.getByRole('heading', { name: 'Ваш висновок' })).toBeVisible()

  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  )
  expect(overflow).toBeLessThanOrEqual(0)
  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(results.violations).toEqual([])
})

test('після простроченої сесії чернетка не переходить до іншого користувача', async ({ page, context }) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)
  const aside = page.getByRole('complementary', { name: 'Висновок експерта' })
  await aside.getByRole('button', { name: 'Почати перевірку' }).click()
  await expect(aside.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()
  await aside.getByLabel('Приватна нотатка').fill('Нотатка першого користувача')
  await aside.getByLabel('Обґрунтування').fill('Незбережене обґрунтування першого')

  // Сесія першого прострочилась, а в тій самій вкладці входить другий.
  server.session = null
  await aside.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await signIn(page, 'b@example.test')
  await expect(page).toHaveURL(new RegExp(`/tenders/${TENDER}$`))

  await expect(aside.getByRole('button', { name: 'Почати перевірку' })).toBeVisible()
  await expect(page.getByText('Нотатка першого користувача')).toHaveCount(0)
  await expect(page.getByText('Незбережене обґрунтування першого')).toHaveCount(0)
})
