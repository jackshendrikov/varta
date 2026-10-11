import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page, type Route } from '@playwright/test'
import type { components } from '../src/lib/api/schema'
import { tender as baseTender, meta as baseMeta } from './support/workspace-server'

const FIRST = '00000000000000000000000000000001'
const SECOND = '00000000000000000000000000000002'
const SCORED = '00000000000000000000000000000003'
const DATASET = 'synthetic-watchlist-dataset'
const meta = {
  ...baseMeta,
  dataset_id: DATASET,
  model_id: 'additive_context_support_v2',
  period: { ...baseMeta.period, from: '2017-01-26' },
  ranking: { stratified: true, score_revision: 'synthetic-revision', scored_share: 0.05 },
}
const rules: components['schemas']['WatchlistRule'][] = [
  {
    code: 'I1',
    name: 'Серія досягає порога',
    state: 'fired',
    summary: 'Серія досягає порога, якого жодна процедура окремо не досягає.',
    threshold: { threshold: { amount: '100000.00', currency: 'UAH' }, basis: 'series', value_to_threshold_ratio: 1.5 },
    series: {
      series_id: 'synthetic-series',
      member_ids: [FIRST, SECOND],
      n_members: 2,
      total: { amount: '150000.00', currency: 'UAH' },
    },
    buyer: null,
    pair: null,
  },
  {
    code: 'I4',
    name: 'Повторна пара',
    summary: 'Щонайменше три попередні договори.',
    state: 'fired',
    threshold: null,
    series: null,
    buyer: null,
    pair: { prior_count_365d: 3, censored: true },
  },
]
const legal: components['schemas']['LegalContext'] = {
  threshold: { amount: '50000.00', currency: 'UAH' },
  range: { lower: { amount: '50000.00', currency: 'UAH' }, upper: { amount: '100000.00', currency: 'UAH' } },
  obligation: 'report',
  obligation_label: 'Прямий договір',
  disclosure: 'mandatory',
  disclosure_label: 'Обов’язкове оприлюднення',
  value_to_threshold_ratio: 1.5,
  ratio_threshold: { amount: '50000.00', currency: 'UAH' },
  valid_from: '2022-10-19',
  valid_to: '2025-12-31',
  legal_source: 'Постанова КМУ № 1178',
  legal_article: 'пункт 11',
  rule_version: 'thresholds-v1',
}
function entry(id: string, level: components['schemas']['IndicatorLevel'] = 1): components['schemas']['WatchlistItem'] {
  const labels = { 1: 'I-1', 2: 'I-2', 3: 'I-3' } as const
  return {
    tender_id: id,
    tender_code: `SYNTH-${id.slice(-1)}`,
    buyer: baseTender.buyer,
    amount: { amount: '75000.00', currency: 'UAH' },
    regime_date: '2024-03-01',
    cpv2: '09',
    region: null,
    level,
    level_label: labels[level],
    fired_count: level === 1 ? 2 : 1,
    rules: level === 1 ? rules : level === 2 ? [rules[0]!] : [rules[1]!],
    rule_states: {
      i1: level !== 3 ? 'fired' : 'not_fired',
      i2: 'not_fired',
      i3: 'unknown',
      i4: level === 2 ? 'not_fired' : 'fired',
    },
    amount_band: '50k_100k',
    buyer_rank: 1,
    queue_position: level === 1 ? 1 : 2,
  }
}
function tender(id: string, scored = false) {
  return {
    ...baseTender,
    id,
    code: `SYNTH-${id.slice(-1)}`,
    title: 'Синтетична процедура',
    tender_value: { amount: scored ? '150000.00' : '75000.00', currency: 'UAH' },
    score: scored ? '0.377540669' : null,
    score_unavailable_reason: scored ? null : 'outside_model_support',
    tail_count: scored ? 3 : null,
    tail_share: scored ? 0.003 : null,
    top_1pct: scored ? true : null,
    stratum: scored ? 'A:100k_200k' : null,
    stratum_n: scored ? 1000 : null,
    stratum_percentile: scored ? 0.999 : null,
    priority_band: scored ? 'A' : null,
    indicator_level: scored ? 3 : 1,
    watchlist_rules: scored ? [rules[1]!] : rules,
    legal_context: scored
      ? {
          ...legal,
          threshold: { amount: '100000.00', currency: 'UAH' },
          range: { lower: { amount: '100000.00', currency: 'UAH' }, upper: null },
          ratio_threshold: { amount: '100000.00', currency: 'UAH' },
        }
      : legal,
    legal_context_unavailable_reason: null,
    subject_signals: {
      threshold_band: false,
      series_sum_crosses_threshold: true,
      buyer_hhi_window: null,
      top_supplier_share_window: 0.6,
      pair_first_time: false,
    },
  }
}
function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })
}

async function mockApi(page: Page, state: 'ready' | 'empty' | 'unpublished' = 'ready') {
  const requests: URL[] = []
  await page.route('**/api/v1/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    if (path === '/api/v1/me')
      return json(route, {
        id: 'synthetic-user',
        email: 'reader@example.test',
        onboarding_completed: true,
        preferences_revision: 1,
      })
    if (path.endsWith('/filters'))
      return json(route, {
        data: {
          dimensions: [],
          supported_filters: { tenders: [], stats: [] },
          supported_sorts: { scored: ['score_desc'], catalog: ['date_desc'] },
        },
        meta,
      })
    if (path === '/api/v1/watchlist') {
      requests.push(url)
      if (state === 'unpublished')
        return json(route, { code: 'watchlist_unavailable', message: '', details: [], correlation_id: 'e2e' }, 503)
      const cursor = url.searchParams.get('cursor')
      const filtered = url.searchParams.get('level') === '3'
      return json(route, {
        items: state === 'empty' ? [] : filtered ? [entry(SECOND, 3)] : cursor ? [entry(SECOND, 2)] : [entry(FIRST)],
        next_cursor: state === 'ready' && !cursor && !filtered ? 'signed-next-cursor' : null,
        has_more: state === 'ready' && !cursor && !filtered,
        dataset_id: DATASET,
        meta,
        watchlist: { dataset_id: DATASET, watchlist_id: 'b'.repeat(64), rules_version: 'rules_v1' },
      })
    }
    if (path === '/api/v1/tenders')
      return json(route, { items: [tender(FIRST)], next_cursor: null, has_more: false, dataset_id: DATASET, meta })
    if (
      path === `/api/v1/tenders/${FIRST}` ||
      path === `/api/v1/tenders/${SECOND}` ||
      path === `/api/v1/tenders/${SCORED}`
    )
      return json(route, { data: tender(path.split('/').at(-1)!, path.endsWith(SCORED)), meta })
    if (path.endsWith('/explanation'))
      return json(route, { data: { explanation: null, unavailable_reason: 'outside_published_cohort' }, meta })
    if (path.endsWith('/related') || path.endsWith('/monitorings') || path === '/api/v1/cases')
      return json(route, { items: [], next_cursor: null, has_more: false, dataset_id: DATASET, meta })
    return json(route, { code: 'not_found', message: '', details: [], correlation_id: 'e2e' }, 404)
  })
  return requests
}
async function noOverflow(page: Page) {
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth),
  ).toBeLessThanOrEqual(0)
}

// Синтетичні відповіді перевіряють взаємодію UI, не повну дослідницьку сукупність.
test('черга підвантажує курсор і відкриває пояснення процедури', async ({ page }, info) => {
  const requests = await mockApi(page)
  await page.goto('/watchlist')
  await expect(page.getByRole('heading', { level: 1, name: 'Черга за індикаторами' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'SYNTH-1' })).toBeVisible()
  await expect(page.getByText(/Стан невідомий/)).toBeVisible()
  await noOverflow(page)
  await page.screenshot({ path: info.outputPath('watchlist.png'), fullPage: true })
  const accessibility = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(accessibility.violations).toEqual([])
  await page.getByRole('button', { name: 'Показати ще' }).click()
  await expect(page.getByRole('link', { name: 'SYNTH-2' })).toBeVisible()
  expect(requests.at(-1)?.searchParams.get('cursor')).toBe('signed-next-cursor')
  expect(requests.at(-1)?.searchParams.get('dataset_id')).toBe(DATASET)
  expect(requests.some((url) => url.searchParams.has('offset'))).toBe(false)
  await page.getByRole('link', { name: 'SYNTH-1' }).click()
  await expect(
    page.getByRole('region', { name: 'Рівень предметних індикаторів' }).getByText('Рівень I-1'),
  ).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Правовий контекст' })).toBeVisible()
  await expect(page.getByText('Прямий договір', { exact: true })).toBeVisible()
  await page.getByText('Процедури серії', { exact: true }).click()
  await expect(page.getByRole('link', { name: SECOND, exact: true })).toBeVisible()
  await noOverflow(page)
  await page.screenshot({ path: info.outputPath('unscored-card.png'), fullPage: true })
  const cardAccessibility = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(cardAccessibility.violations).toEqual([])
})

test('фільтр рівня I-3 змінює відбір і скидає курсор', async ({ page }) => {
  const requests = await mockApi(page)
  await page.goto('/watchlist')
  await expect(page.getByRole('link', { name: 'SYNTH-1' })).toBeVisible()
  await page.getByRole('combobox', { name: 'Рівень', exact: true }).click()
  await page.getByRole('option', { name: /I-3:/ }).click()
  await page.getByLabel('Розділ CPV', { exact: true }).fill('09')
  await page.getByRole('button', { name: 'Застосувати', exact: true }).click()
  await expect(page).toHaveURL(/level=3/)
  await expect(page.getByRole('link', { name: 'SYNTH-2' })).toBeVisible()
  expect(requests.at(-1)?.searchParams.get('level')).toBe('3')
  expect(requests.at(-1)?.searchParams.get('cpv2')).toBe('09')
  expect(requests.at(-1)?.searchParams.get('cursor')).toBeNull()
  await noOverflow(page)
})
test('картка з балом і шухляда показують контекст', async ({ page }, info) => {
  await mockApi(page)
  await page.goto(`/tenders/${SCORED}`)
  await expect(page.getByText('Вище, ніж у 99% процедур близької суми')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Предметні індикатори' })).toBeVisible()
  await noOverflow(page)
  await page.screenshot({ path: info.outputPath('scored-card.png'), fullPage: true })
  await page.goto('/tenders')
  const open = page.getByRole('button', { name: 'Деталі: SYNTH-1', exact: true })
  await open.click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByText('Рівень I-1')).toBeVisible()
  await expect(dialog.getByRole('heading', { name: 'Правовий контекст' })).toBeVisible()
  await noOverflow(page)
  await dialog.screenshot({ path: info.outputPath('drawer.png') })
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
  await expect(open).toBeFocused()
})
test('порожня й неопублікована черги пояснюють стан', async ({ page }) => {
  await mockApi(page, 'empty')
  await page.goto('/watchlist')
  await expect(page.getByRole('heading', { name: 'У типовому списку поки немає процедур' })).toBeVisible()
  await page.unroute('**/api/v1/**')
  await mockApi(page, 'unpublished')
  await page.reload()
  await expect(page.getByText(/ще не опубліковано/)).toBeVisible()
  await noOverflow(page)
})
