import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '@playwright/test'
import type { components } from '../../src/lib/api/schema'
import { formatCount } from '../../src/lib/format'

type Dataset = components['schemas']['DatasetMeta']
type Overview = components['schemas']['StatsOverview']
type Envelope<T> = { data: T; meta: components['schemas']['DatasetMeta'] }

const SESSION_COOKIE_NAME = 'varta_session'
const MOBILE_VIEWPORT = { width: 360, height: 800 }
const AXE_TAGS = ['wcag2a', 'wcag2aa', 'wcag22aa']

/** Реальна серверна сесія передається лише через пам'ять процесу, без файлів і поштових запитів. */
test.beforeEach(async ({ context, baseURL }) => {
  const token = process.env.VARTA_LIVE_SESSION_TOKEN
  if (!token || !/^[A-Za-z0-9_-]+$/.test(token) || !baseURL) {
    throw new Error('A valid server session must be supplied in VARTA_LIVE_SESSION_TOKEN')
  }
  await context.addCookies([{ name: SESSION_COOKIE_NAME, value: token, url: baseURL, httpOnly: true, sameSite: 'Lax' }])
  const session = await context.request.get('/api/v1/me')
  expect(session.status(), 'The server must validate the supplied session').toBe(200)
})

test('реальні фільтри процедур: рідкісні значення, порожні вибірки й застосування у формі', async ({
  context,
  page,
}) => {
  test.setTimeout(180_000)
  const filters = await context.request.get('/api/v1/filters')
  expect(filters.status()).toBe(200)
  const dimensions = (await filters.json()).data.dimensions as components['schemas']['FilterDimension'][]
  const indicator = dimensions.find(({ id }) => id === 'binary_indicator')!.values[0]!.value
  const region = dimensions
    .find(({ id }) => id === 'region')!
    .values.find(({ coverage }) => coverage.observed > 0)!.value
  const cases: Record<string, string>[] = [
    { category: 'works' },
    { category: 'services' },
    { region },
    { region: 'unknown' },
    { cpv: '09130' },
    { cpv: '99999' },
    { enriched: 'false' },
    { disclosure: 'voluntary' },
    { disclosure: 'deferred' },
    { procurement_method_type: 'aboveThresholdUA' },
    { monitoring_status: 'active' },
    { monitoring_status: 'unknown' },
    ...['signal', 'no_signal', 'observed', 'missing'].map((indicator_state) => ({ indicator, indicator_state })),
    { q: 'unlikelywordthatcannotmatch' },
    { amount_max: '100000' },
  ]
  for (const population of ['scored', 'catalog']) {
    for (const filter of cases) {
      const response = await context.request.get('/api/v1/tenders', {
        params: { population, currency: 'UAH', ...filter },
      })
      expect(response.status(), `${population}: ${Object.keys(filter).join(', ')}`).toBe(200)
      const body = (await response.json()) as components['schemas']['TenderPage']
      if (filter.category) expect(body.items.every(({ category }) => category === filter.category)).toBe(true)
      if (filter.cpv) expect(body.items.every(({ cpv }) => cpv === filter.cpv)).toBe(true)
      if (filter.enriched) expect(body.items.every(({ enriched }) => enriched === false)).toBe(true)
      if (filter.disclosure) expect(body.items.every(({ disclosure }) => disclosure === filter.disclosure)).toBe(true)
      if (filter.q) expect(body.items).toHaveLength(0)
    }
  }
  await page.goto('/tenders')
  await page.getByRole('combobox', { name: 'Категорія предмета' }).click()
  await page.getByRole('option', { name: 'Роботи', exact: true }).click()
  const response = page.waitForResponse((response) => {
    const url = new URL(response.url())
    return url.pathname === '/api/v1/tenders' && url.searchParams.get('category') === 'works'
  })
  await page.getByRole('button', { name: 'Застосувати', exact: true }).click()
  expect((await response).status()).toBe(200)
  await expect(page).toHaveURL(/category=works/)
  await expect(page.getByRole('button', { name: 'Деталі', exact: true }).first()).toBeVisible()
  await expect(page.getByText('Сховище тимчасово недоступне', { exact: true })).toHaveCount(0)
})

test('реальна аналітика: числа API, один dataset, режими, browser back та доступність 360px', async ({
  page,
  context,
}, testInfo) => {
  const datasetResponse = await context.request.get('/api/v1/meta/dataset')
  expect(datasetResponse.status()).toBe(200)
  const dataset = (await datasetResponse.json()) as Envelope<Dataset>
  const datasetId = dataset.data.dataset_id
  const overviewResponse = await context.request.get('/api/v1/stats/overview', {
    params: { dataset_id: datasetId, currency: 'UAH', comparison: 'comparable' },
  })
  expect(overviewResponse.status()).toBe(200)
  const overview = (await overviewResponse.json()) as Envelope<Overview>
  const statsReads: { datasetId: string | null; status: number }[] = []
  page.on('response', (response) => {
    const url = new URL(response.url())
    if (url.pathname.startsWith('/api/v1/stats/')) {
      statsReads.push({ datasetId: url.searchParams.get('dataset_id'), status: response.status() })
    }
  })

  await page.goto('/analytics')
  await expect(page.getByRole('heading', { name: 'Огляд даних', exact: true })).toBeVisible()
  await expect(page.getByText(formatCount(overview.data.n_catalog), { exact: true }).first()).toBeVisible()
  await expect(page.getByText(formatCount(overview.data.n_scored), { exact: true }).first()).toBeVisible()
  const months = page.getByRole('table', { name: 'Процедури по місяцях', exact: true })
  const cpv = page.getByRole('table', { name: 'Розділи CPV', exact: true })
  await expect(months).toBeVisible()
  await expect(cpv).toBeVisible()
  await expect(page.getByText(/Завантажуємо решту/)).toHaveCount(0)
  await page.getByRole('button', { name: 'Усі режими розкриття', exact: true }).click()
  await expect(page).toHaveURL(/mode=all/)
  await expect(months.getByRole('columnheader', { name: 'Розкриття' })).toBeVisible()
  await page.goBack()
  await expect(page.getByRole('button', { name: 'Обов’язкове розкриття', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  )
  await expect(page.getByText(/Завантажуємо решту/)).toHaveCount(0)
  await page.setViewportSize(MOBILE_VIEWPORT)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  const axe = await new AxeBuilder({ page }).withTags(AXE_TAGS).analyze()
  expect(axe.violations.map(({ id }) => id)).toEqual([])
  expect(statsReads.length).toBeGreaterThan(0)
  expect(statsReads.every((read) => read.datasetId === datasetId && read.status === 200)).toBe(true)
  await testInfo.attach('real-api-summary', {
    body: JSON.stringify({ source: 'real API', n_catalog: overview.data.n_catalog, stats_requests: statsReads.length }),
    contentType: 'application/json',
  })
})

test('реальна методика: узгоджена модель, походження даних та доступність 360px', async ({ page, context }) => {
  const response = await context.request.get('/api/v1/meta/model')
  expect(response.status()).toBe(200)
  const model = (await response.json()) as Envelope<components['schemas']['ModelMeta']>
  await page.setViewportSize(MOBILE_VIEWPORT)
  await page.goto('/methodology')
  await page.getByText('Версії моделі й даних', { exact: true }).click()
  await expect(page.getByText(model.data.model_id, { exact: true })).toBeVisible()
  await expect(page.getByText(model.data.artifact_sha256, { exact: true })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Звідки беруться дані' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  const axe = await new AxeBuilder({ page }).withTags(AXE_TAGS).analyze()
  expect(axe.violations.map(({ id }) => id)).toEqual([])
})
