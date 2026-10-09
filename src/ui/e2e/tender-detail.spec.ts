import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page, type Route } from '@playwright/test'

// Синтетичні відповіді API: сценарій перевіряє картку, а не реальні числа даних.
const TENDER = '00000000000000000000000000000001'
const UNSCORED = '00000000000000000000000000000002'
const DATASET = 'synthetic-dataset'
const sha = 'a'.repeat(64)
const instant = '2026-10-01T00:00:00Z'
const coverage = {
  observed: 1000,
  eligible: 1000,
  unit: 'procedures',
  status: 'complete',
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
  built_at: instant,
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

function tender(id: string, overrides: Record<string, unknown> = {}) {
  return {
    id,
    code: `SYNTH-${id.slice(-1)}`,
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
    ...overrides,
  }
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
    contributions: [
      {
        feature: 'amount',
        label: 'Сума процедури',
        contribution: 0.7,
        model_value: 1.2,
        observed: true,
        raw_value: '100000.00',
        raw_unavailable_reason: null,
      },
      {
        feature: 'region',
        label: 'Регіон',
        contribution: -0.2,
        model_value: null,
        observed: false,
        raw_value: null,
        raw_unavailable_reason: 'Сире значення не збережено',
      },
    ],
  },
  unavailable_reason: null,
}

function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(body),
  })
}

// Фіксуємо запити до пояснення: для нескорованої процедури їх не має бути.
async function mockApi(page: Page) {
  const explanationRequests: string[] = []
  await page.route('**/api/v1/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname

    if (path === '/api/v1/me') return json(route, profile)
    if (path === '/api/v1/tenders') {
      return json(route, {
        items: [tender(TENDER)],
        next_cursor: null,
        has_more: false,
        dataset_id: DATASET,
        meta,
      })
    }
    if (path === `/api/v1/tenders/${TENDER}`) {
      return json(route, { data: tender(TENDER), meta })
    }
    if (path === `/api/v1/tenders/${UNSCORED}`) {
      return json(route, {
        data: tender(UNSCORED, {
          score: null,
          score_unavailable_reason: 'insufficient_inputs',
          top_1pct: null,
          tail_share: null,
          tail_count: null,
        }),
        meta,
      })
    }
    if (path === `/api/v1/tenders/${TENDER}/explanation`) {
      return json(route, { data: explanation, meta })
    }
    if (path.endsWith('/explanation')) {
      explanationRequests.push(path)
      return json(route, {
        data: {
          explanation: null,
          unavailable_reason: 'outside_published_cohort',
        },
        meta,
      })
    }
    if (path.endsWith('/monitorings') || path.endsWith('/related')) {
      return json(route, {
        items: [],
        dataset_id: DATASET,
        has_more: false,
        next_cursor: null,
        meta,
      })
    }
    return json(route, { code: 'not_found', message: '', details: [], correlation_id: 'e2e' }, 404)
  })
  return explanationRequests
}

test('картка відкривається з рядка стрічки, пояснює бал і повертає назад до стрічки', async ({ page }) => {
  await mockApi(page)
  await page.goto('/tenders?population=scored')

  await page.getByRole('link', { name: 'Синтетична закупівля' }).first().click()

  await expect(page).toHaveURL(new RegExp(`/tenders/${TENDER}$`))
  await expect(page.getByRole('heading', { level: 1, name: 'Синтетична закупівля' })).toBeVisible()
  const table = page.getByRole('table', { name: /внески/i })
  await expect(table.getByRole('row', { name: /Регіон/ })).toContainText('підставила типове')
  await expect(table.getByRole('row', { name: /Сума процедури/ })).toContainText('+0,700')

  await page.getByRole('button', { name: 'Назад' }).click()
  await expect(page).toHaveURL(/\/tenders\?population=scored$/)
})

test('пряма адреса нескорованої процедури показує причину без запиту пояснення', async ({ page }) => {
  const explanationRequests = await mockApi(page)
  await page.goto(`/tenders/${UNSCORED}`)

  await expect(page.getByText('Процедуру не оцінено: Недостатньо вхідних даних для оцінки')).toBeVisible()
  await expect(page.getByRole('link', { name: 'До стрічки процедур' })).toBeVisible()
  // Дочірні секції мають завершитися, перш ніж рахувати запити пояснення.
  await expect(page.getByText('Пов’язаних процедур не знайдено.')).toBeVisible()
  expect(explanationRequests).toHaveLength(0)
})

test('картка процедури без горизонтального прокручування на 360 px і без порушень доступності', async ({
  page,
}, testInfo) => {
  await mockApi(page)
  await page.setViewportSize({ width: 360, height: 800 })
  await page.goto(`/tenders/${TENDER}`)
  await expect(page.getByRole('table', { name: /внески/i })).toBeVisible()

  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  )
  expect(overflow).toBeLessThanOrEqual(0)

  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(results.violations).toEqual([])
  await page.screenshot({ path: testInfo.outputPath('tender-card-mobile.png'), fullPage: true })
})

test('шухляда закривається Escape і повертає фокус до кнопки процедури', async ({ page }, testInfo) => {
  await mockApi(page)
  await page.goto('/tenders')
  const open = page.getByRole('button', { name: /деталі/i }).first()
  await open.click()
  const dialog = page.getByRole('dialog')
  const fullCard = dialog.getByRole('link', { name: 'Відкрити повну картку' })
  await expect(fullCard).toBeVisible()
  const dialogBox = (await dialog.boundingBox())!
  const buttonBox = (await fullCard.boundingBox())!
  expect(Math.abs(buttonBox.x + buttonBox.width / 2 - (dialogBox.x + dialogBox.width / 2))).toBeLessThan(1)
  await dialog.screenshot({ path: testInfo.outputPath('tender-preview.png') })
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(open).toBeFocused()
})
