import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page, type Route } from '@playwright/test'

// Синтетичні відповіді API: сценарій перевіряє навігацію і стани, а не реальні числа даних.
const BUYER = '00000001'
const DATASET = 'synthetic-dataset'
const sha = 'a'.repeat(64)
const coverage = {
  observed: 800,
  eligible: 1000,
  unit: 'procedures',
  status: 'partial',
  reason: null,
}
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
const profile = {
  id: '00000000-0000-4000-8000-000000000001',
  email: 'reader@example.test',
  onboarding_completed: true,
  preferences_revision: 1,
}

const buyer = {
  id: BUYER,
  name: 'Синтетичний замовник А',
  region: null,
  n_catalog: 40,
  n_scored: 20,
  n_top_1pct: 2,
  top_share: 0.1,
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

function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(body),
  })
}

function pageOf(items: unknown[]) {
  return {
    items,
    next_cursor: null,
    has_more: false,
    dataset_id: DATASET,
    meta,
  }
}

async function mockApi(page: Page) {
  await page.route('**/api/v1/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    const base = `/api/v1/buyers/${BUYER}`
    if (path === '/api/v1/me') return json(route, profile)
    if (path === '/api/v1/buyers') return json(route, pageOf([buyer]))
    if (path === base) return json(route, { data: buyer, meta })
    if (path === `${base}/activity`) {
      return json(route, {
        data: {
          currency: 'UAH',
          date_from: '2024-01-01',
          date_to: '2024-02-01',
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
              reason: null,
            },
          ],
        },
        meta,
      })
    }
    if (path === `${base}/concentration`) {
      return json(route, {
        data: {
          currency: 'UAH',
          date_from: '2024-01-01',
          date_to: '2024-02-01',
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
          ],
        },
        meta,
      })
    }
    if (path === `${base}/suppliers`) {
      return json(route, {
        ...pageOf([]),
        summary: {
          buyer_id: BUYER,
          n_procedures: 0,
          procedure_amount: null,
          attributed_amount: null,
          unattributed_amount: null,
          unattributed_n_procedures: 0,
          unattributed_tender_ids: [],
          coverage,
          money_coverage: coverage,
        },
      })
    }
    if (path === `${base}/monitorings`) return json(route, pageOf([monitoring]))
    if (path === `${base}/series`) return json(route, pageOf([]))
    return json(route, { code: 'not_found', message: '', details: [], correlation_id: 'e2e' }, 404)
  })
}

test('замовник відкривається зі списку і показує моніторинги з часовою групою', async ({ page }) => {
  await mockApi(page)
  await page.goto('/buyers')

  await page.getByRole('link', { name: 'Синтетичний замовник А' }).click()

  await expect(page).toHaveURL(new RegExp(`/buyers/${BUYER}$`))
  await expect(page.getByRole('heading', { level: 1, name: 'Синтетичний замовник А' })).toBeVisible()
  const tabs = page.getByRole('navigation', { name: 'Розділи замовника' })
  await expect(tabs.getByRole('link', { name: 'Огляд', exact: true })).toHaveAttribute('aria-current', 'page')
  await page.getByRole('link', { name: 'Моніторинги', exact: true }).click()
  await expect(tabs.getByRole('link', { name: 'Моніторинги', exact: true })).toHaveAttribute('aria-current', 'page')
  await expect(tabs.getByRole('link', { name: 'Огляд', exact: true })).not.toHaveAttribute('aria-current', 'page')
  await expect(page).toHaveURL(/tab=monitorings/)
  await expect(page.getByRole('region', { name: /моніторинги замовника/i })).toContainText('Завершено у джерелі')
  await expect(page.getByRole('link', { name: 'Відкрити процедуру' })).toHaveAttribute('href', '/tenders/t-1')
})

test('профіль на 360 px без прокручування сторінки і з перевіркою доступності', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 360, height: 800 })
  await mockApi(page)
  await page.goto(`/buyers/${BUYER}`)

  await expect(page.getByRole('heading', { level: 1, name: 'Синтетичний замовник А' })).toBeVisible()
  await expect(page.getByRole('img', { name: /кількість процедур по місяцях/i })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']).analyze()
  expect(result.violations).toEqual([])
  await page.screenshot({ path: testInfo.outputPath('buyer-profile-mobile.png'), fullPage: true })
})

test('після останньої сторінки моніторингів фокус лишається на повідомленні списку', async ({ page }) => {
  await mockApi(page)
  await page.route(`**/api/v1/buyers/${BUYER}/monitorings*`, (route) => {
    const last = new URL(route.request().url()).searchParams.has('cursor')
    return json(route, {
      ...pageOf([{ ...monitoring, id: last ? 'last' : 'first' }]),
      next_cursor: last ? null : 'next-page',
      has_more: !last,
    })
  })
  await page.goto(`/buyers/${BUYER}?tab=monitorings`)
  const more = page.getByRole('button', { name: 'Показати ще' })
  await more.focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('status').filter({ hasText: 'Усі записи показано.' })).toBeFocused()
  await expect(page.getByRole('link', { name: 'Відкрити процедуру' })).toHaveCount(2)
})

test('лінії концентрації розриваються в цензурованому місяці і відтворюють таблицю', async ({ page }) => {
  await mockApi(page)
  await page.route(`**/api/v1/buyers/${BUYER}/concentration*`, (route) =>
    json(route, {
      data: {
        currency: 'UAH',
        date_from: '2024-01-01',
        date_to: '2024-05-01',
        points: [1, 2, 3, 4, 5].map((month) => ({
          as_of: `2024-0${month}-01`,
          state: month === 3 ? 'censored' : 'observed',
          hhi: month === 3 ? null : 0.4,
          top_supplier_share: month === 3 ? null : 0.6,
          window_days: 365,
          window_start: '2023-01-01',
          support: 12,
          reason: month === 3 ? 'deferred_disclosure' : null,
          coverage,
          award_dates_observed: 12,
          left_censored: false,
          deferred_censored: month === 3,
          date_field: 'regime_date',
        })),
      },
      meta,
    }),
  )
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto(`/buyers/${BUYER}`)
  const chart = page.getByRole('img', { name: /індекс концентрації \(HHI\) і частка/i })
  await expect(chart.locator('.recharts-line-curve')).toHaveCount(2)
  const paths = await chart
    .locator('.recharts-line-curve')
    .evaluateAll((curves) => curves.map((curve) => curve.getAttribute('d')))
  expect(paths.map((path) => path?.match(/M/g)?.length)).toEqual([2, 2])
  await page.getByRole('button', { name: /Показати таблицю.*концентрація/ }).click()
  await expect(page.getByRole('table', { name: /концентрація/i }).getByText('Немає даних')).toHaveCount(2)
})
