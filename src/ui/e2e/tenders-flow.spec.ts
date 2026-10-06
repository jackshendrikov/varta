import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page, type Route } from '@playwright/test'

// Синтетичні відповіді API: сценарій перевіряє UI, а не реальні числа даних.
const DATASET = 'synthetic-dataset'
const PAGE_SIZE = 100
const TOTAL_PAGES = 10
const sha = 'a'.repeat(64)
const instant = '2026-10-01T00:00:00Z'

const meta = {
  dataset_id: DATASET,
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
  built_at: instant,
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

const profile = {
  id: '00000000-0000-4000-8000-000000000001',
  email: 'reader@example.test',
  onboarding_completed: true,
  preferences_revision: 1,
}

function tender(index: number) {
  return {
    id: String(index).padStart(32, '0'),
    code: `SYNTH-${index}`,
    title: `Синтетична закупівля ${index}`,
    buyer: { id: '00012345', name: 'Синтетичний замовник' },
    regime_date: '2024-03-01',
    cpv: '09130',
    region: null,
    category: 'goods',
    segment: 'A',
    procurement_method_type: 'reporting',
    tender_value: { amount: '100000.00', currency: 'UAH' },
    disclosure: 'mandatory',
    enriched: true,
    score: '0.500000000',
    score_unavailable_reason: null,
    tail_count: 3,
    reference_n: 1000,
    tail_share: 0.003,
    top_1pct: true,
  }
}

function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(body),
  })
}

async function mockApi(
  page: Page,
  options: { conflictOnCursor?: string } = {},
) {
  let signedIn = false
  await page.route('**/api/v1/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    const method = route.request().method()

    if (path === '/api/v1/auth/csrf') {
      return json(route, {
        csrf_token: 'test-token',
        expires_at: '2099-01-01T00:00:00Z',
      })
    }
    if (path === '/api/v1/auth/email/start' && method === 'POST') {
      return json(
        route,
        {
          challenge_id: '00000000-0000-4000-8000-0000000000aa',
          expires_at: instant,
          retry_after_seconds: 60,
        },
        202,
      )
    }
    if (path === '/api/v1/auth/email/verify' && method === 'POST') {
      signedIn = true
      return json(route, {
        user: { id: profile.id },
        onboarding_completed: true,
      })
    }
    if (path === '/api/v1/auth/logout' && method === 'POST') {
      signedIn = false
      return route.fulfill({ status: 204 })
    }
    if (path === '/api/v1/me') {
      return signedIn
        ? json(route, profile)
        : json(
            route,
            {
              code: 'session_required',
              message: 'Потрібен вхід',
              details: [],
              correlation_id: 'c',
            },
            401,
          )
    }
    if (path === '/api/v1/stats/overview') {
      return json(route, {
        data: {
          n_catalog: 12877960,
          n_scored: 151000,
          n_top_1pct: 1510,
          amounts: [{ amount: '987654321.00', currency: 'UAH' }],
          money_coverage: {
            observed: 1,
            eligible: 1,
            unit: 'procedures',
            status: 'complete',
            reason: null,
          },
          exclusions: [],
        },
        meta,
      })
    }
    if (path === '/api/v1/buyers') {
      return json(route, {
        items: [
          {
            id: '00012345',
            name: 'Синтетичний замовник',
            region: null,
            n_catalog: 40,
            n_scored: 30,
            n_top_1pct: 4,
            top_share: 0.1333,
            max_score: '0.912000000',
            top_amounts: [],
            total_amounts: [],
            coverage: {
              observed: 30,
              eligible: 40,
              unit: 'procedures',
              status: 'partial',
              reason: 'Частина без балу',
            },
            first_date: '2023-01-01',
            last_date: '2025-06-01',
            scope: 'published_catalog_all_currencies',
            date_from: null,
            date_to: null,
            currency: null,
            cpv: null,
          },
        ],
        next_cursor: null,
        has_more: false,
        dataset_id: DATASET,
        meta,
      })
    }
    if (path === '/api/v1/filters') {
      return json(route, {
        data: {
          dimensions: [
            {
              id: 'region',
              label: 'Регіон',
              values: [
                {
                  value: 'UA-30',
                  label: 'м. Київ',
                  coverage: {
                    observed: 1,
                    eligible: 1,
                    unit: 'dictionary_entries',
                    status: 'complete',
                    reason: null,
                  },
                },
              ],
            },
          ],
          supported_filters: {},
          supported_sorts: {},
        },
        meta,
      })
    }
    if (path === '/api/v1/tenders') {
      const cursor = url.searchParams.get('cursor')
      if (cursor === options.conflictOnCursor) {
        return json(
          route,
          {
            code: 'dataset_changed',
            message: 'Знімок змінився',
            details: [],
            correlation_id: 'c',
          },
          409,
        )
      }
      const pageIndex = cursor ? Number(cursor.replace('page-', '')) : 0
      const start = pageIndex * PAGE_SIZE
      const items = Array.from({ length: PAGE_SIZE }, (_, offset) =>
        tender(start + offset),
      )
      const next = pageIndex + 1 < TOTAL_PAGES ? `page-${pageIndex + 1}` : null
      return json(route, {
        items,
        next_cursor: next,
        has_more: next !== null,
        dataset_id: DATASET,
        meta,
      })
    }
    return json(
      route,
      {
        code: 'resource_not_found',
        message: 'Не знайдено',
        details: [],
        correlation_id: 'c',
      },
      404,
    )
  })
}

async function signIn(page: Page, startPath: string) {
  await page.goto(startPath)
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await page.getByLabel('Електронна пошта').fill('reader@example.test')
  await page.getByRole('button', { name: 'Надіслати код' }).click()
  await page.getByLabel('Код із листа').fill('123456')
  await page.getByRole('button', { name: 'Увійти' }).click()
}

test('вхід повертає на запитаний відбір, а не на початкову сторінку', async ({
  page,
}) => {
  await mockApi(page)
  await signIn(page, '/tenders?cpv=09130')
  await expect(page).toHaveURL(/\/tenders\?cpv=09130$/)
  await expect(
    page.getByRole('heading', { level: 1, name: 'Процедури' }),
  ).toBeVisible()
  await expect(page.getByLabel('Код CPV')).toHaveValue('09130')
})

test('KPI мають знаменник і адреса огляду відновлюється назад', async ({
  page,
}) => {
  await mockApi(page)
  await signIn(page, '/dashboard')
  await expect(
    page.getByRole('heading', { level: 1, name: 'Огляд закупівель' }),
  ).toBeVisible()
  await expect(
    page.getByText('З 151 000 оцінених. Однаковий бал дає однакову позначку.'),
  ).toBeVisible()
  await page.goto('/tenders')
  await page.goBack()
  await expect(
    page.getByRole('heading', { level: 1, name: 'Огляд закупівель' }),
  ).toBeVisible()
})

test('віртуалізована стрічка на 1000 рядків тримає DOM обмеженим', async ({
  page,
}, testInfo) => {
  await mockApi(page)
  await signIn(page, '/tenders')
  const region = page.getByRole('region', {
    name: 'Список процедур, прокручується',
  })
  await expect(region).toBeVisible()

  // Прокрутка має довантажити всі десять сторінок, але в DOM лишаються лише видимі рядки.
  await expect
    .poll(
      async () => {
        await region.evaluate((element) => {
          element.scrollTop = element.scrollHeight
        })
        return page.locator('li[data-index="999"]').count()
      },
      { timeout: 20_000 },
    )
    .toBe(1)
  expect(await page.locator('li[data-index]').count()).toBeLessThan(80)
  await page.screenshot({ path: testInfo.outputPath('tenders-1000-rows.png') })
})

test('конфлікт знімка показує перечитування без втрати фільтрів', async ({
  page,
}) => {
  await mockApi(page, { conflictOnCursor: 'page-2' })
  await signIn(page, '/tenders?cpv=09130')
  await expect(
    page.getByRole('region', { name: 'Список процедур, прокручується' }),
  ).toBeVisible()
  await page.getByRole('button', { name: 'Показати ще' }).click()
  await page.getByRole('button', { name: 'Показати ще' }).click()
  const alert = page.getByRole('alert').filter({ hasText: 'Дані оновилися' })
  await expect(alert).toBeVisible()
  await expect(page.getByLabel('Код CPV')).toHaveValue('09130')
  await alert.getByRole('button', { name: 'Оновити стрічку' }).click()
  await expect(alert).toHaveCount(0)
  await expect(page.getByLabel('Код CPV')).toHaveValue('09130')
})

test('сторінка стрічки без горизонтального прокручування на 360 px і без порушень доступності', async ({
  page,
}) => {
  await page.setViewportSize({ width: 360, height: 800 })
  await mockApi(page)
  await signIn(page, '/tenders')
  await page.goto('/tenders')
  await expect(
    page.getByRole('heading', { level: 1, name: 'Процедури' }),
  ).toBeVisible()
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true)
  const result = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag22aa'])
    .analyze()
  expect(result.violations).toEqual([])
})
