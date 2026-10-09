// Синтетичний сервер із власниками для наскрізних сценаріїв; реального бекенду в цих тестах немає.
import type { BrowserContext, Page, Route } from '@playwright/test'

// Синтетичний сервер із власниками: перевіряє, що інтерфейс не змішує дані двох користувачів.
export const TENDER = '00000000000000000000000000000001'
export const DATASET = 'synthetic-dataset'
export const sha = 'a'.repeat(64)
export const instant = '2026-10-01T00:00:00Z'
const coverage = { observed: 1000, eligible: 1000, unit: 'procedures', status: 'complete', reason: null }
export const meta = {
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
export const tender = {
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
export const explanation = {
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
export const rubric = {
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

export const profiles: Record<
  Owner,
  { id: string; email: string; onboarding_completed: boolean; preferences_revision: number }
> = {
  a: { id: 'user-a', email: 'a@example.test', onboarding_completed: true, preferences_revision: 1 },
  b: { id: 'user-b', email: 'b@example.test', onboarding_completed: true, preferences_revision: 1 },
}

export function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })
}

export function failure(route: Route, code: string, status: number) {
  return json(route, { code, message: '', details: [], correlation_id: 'e2e' }, status)
}

const partialCoverage = {
  observed: 900,
  eligible: 1000,
  unit: 'procedures',
  status: 'partial',
  reason: 'Не всі суми відомі',
}

function monthlyPoint(month: string, disclosure: string, count: number, censored = false) {
  return {
    month,
    disclosure,
    count: censored ? null : count,
    amount: censored ? null : { amount: `${count}000.00`, currency: 'UAH' },
    state: censored ? 'censored' : 'observed',
    reason: censored ? 'Відкладене розкриття; спостережені дані не відображають повну сукупність' : null,
    coverage,
  }
}

function statsGroup(key: string, disclosure: string, count: number) {
  return {
    key,
    label: key,
    disclosure,
    numerator: count,
    denominator: 1000,
    count,
    amount: { amount: `${count}00.00`, currency: 'UAH' },
    coverage,
  }
}

/** Читання макроаналітики, фільтрів і метаданих; сторінки місяців і CPV йдуть за курсором. */
function readEndpoint(path: string, url: URL): unknown {
  const second = url.searchParams.get('cursor') === 'page-2'
  const envelope = (data: unknown) => ({ data, meta })
  const page = (points: unknown[], groups: unknown[]) =>
    envelope({ points, groups, exclusions: [], next_cursor: second ? null : 'page-2', has_more: !second })
  if (path === '/stats/overview') {
    return envelope({
      n_catalog: 1000,
      n_scored: 800,
      n_top_1pct: 8,
      amounts: [{ amount: '123456789.00', currency: 'UAH' }],
      money_coverage: partialCoverage,
      exclusions: [{ reason: 'deferred: виключено з порівнянної сукупності', count: 40, unit: 'procedures' }],
    })
  }
  if (path === '/stats/regions') {
    return envelope([
      {
        region: 'м. Київ',
        n_catalog: 1000,
        n_scored: 800,
        n_top_1pct: 8,
        amounts: [{ amount: '123456789.00', currency: 'UAH' }],
        money_coverage: partialCoverage,
        exclusions: [],
      },
    ])
  }
  if (path === '/stats/monthly') {
    const all = url.searchParams.get('comparison') === 'all'
    const points = second
      ? [monthlyPoint('2024-03', 'mandatory', 9), monthlyPoint('2024-05', 'mandatory', 12)]
      : [monthlyPoint('2024-01', 'mandatory', 7), monthlyPoint('2024-02', 'mandatory', 11)]
    if (all && !second) points.push(monthlyPoint('2022-04', 'deferred', 0, true))
    return page(points, [])
  }
  if (path === '/stats/cpv') {
    return page([], second ? [statsGroup('33', 'mandatory', 500)] : [statsGroup('09', 'mandatory', 120)])
  }
  if (path === '/stats/disclosure') {
    return envelope({
      points: [],
      groups: [statsGroup('mandatory', 'mandatory', 900), statsGroup('deferred', 'deferred', 100)],
      exclusions: [],
      next_cursor: null,
      has_more: false,
    })
  }
  if (path === '/meta/dataset') {
    return envelope({
      ...meta,
      scope_description: 'Каталог завершених процедур; це не всі закупівлі чи платежі',
      completed_only: true,
      sources: ['prozorro_csv'],
    })
  }
  if (path === '/meta/model') {
    return envelope({
      model_id: meta.model_id,
      artifact_sha256: sha,
      feature_names: ['log_amount', 'audit_laplace_rate_365d'],
      training_period: { from: '2022-03-01', to: '2024-12-31' },
      explanation_space: 'log_odds',
      output_link: 'sigmoid',
      limitations: ['Бал є пріоритетом перевірки, а не ймовірністю порушення.'],
    })
  }
  if (path === '/filters') {
    return envelope({
      dimensions: [],
      supported_filters: { tenders: [], stats: [] },
      supported_sorts: { scored: ['score_desc'], catalog: ['date_desc'] },
    })
  }
  if (path === '/tenders') {
    return { items: [tender], next_cursor: null, has_more: false, dataset_id: DATASET, meta }
  }
  if (path === '/buyers') {
    return { items: [], next_cursor: null, has_more: false, dataset_id: DATASET, meta }
  }
  return null
}

export async function installServer(context: BrowserContext, initial: Owner | null = 'a') {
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
    const read = readEndpoint(path, url)
    if (read) return json(route, read)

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
      if (!caseMatch[2] && method === 'DELETE') {
        if (request.headers()['if-match'] !== `"${item.revision}"`) return failure(route, 'revision_conflict', 409)
        server.cases = server.cases.filter((entry) => entry.item.id !== item.id)
        server.reviews = server.reviews.filter((entry) => entry.caseId !== item.id)
        return route.fulfill({ status: 204 })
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

export async function signIn(page: Page, email: string) {
  await page.getByLabel('Електронна пошта').fill(email)
  await page.getByRole('button', { name: 'Надіслати код' }).click()
  await page.getByLabel('Код із листа').fill('123456')
  await page.getByRole('button', { name: 'Увійти' }).click()
}
