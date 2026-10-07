import { performance } from 'node:perf_hooks'
import { expect, test, type CDPSession } from '@playwright/test'
import { DATASET, installServer, meta, tender } from '../support/workspace-server'

const PAGE_SIZE = 100
const TOTAL_ROWS = 1000
const MAX_RENDERED_ROWS = 80
const INTERACTION_SAMPLES = 10

/** CDP повертає лише агреговані числові метрики; heap snapshots і вміст записів не зберігаються. */
async function heapMetrics(session: CDPSession) {
  await session.send('HeapProfiler.collectGarbage')
  const result = (await session.send('Performance.getMetrics')) as {
    metrics: { name: string; value: number }[]
  }
  const metrics = new Map(result.metrics.map(({ name, value }) => [name, value]))
  return {
    used_bytes: metrics.get('JSHeapUsedSize') ?? null,
    allocated_bytes: metrics.get('JSHeapTotalSize') ?? null,
  }
}

test('1000 синтетичних рядків: обмежений DOM, час взаємодії й використана пам’ять', async ({
  page,
  context,
}, testInfo) => {
  await installServer(context)
  const servedPages = new Set<number>()
  await context.route('**/api/v1/tenders?**', (route) => {
    const url = new URL(route.request().url())
    const offset = Number(url.searchParams.get('cursor') ?? '0')
    servedPages.add(offset / PAGE_SIZE)
    const next = offset + PAGE_SIZE
    return route.fulfill({
      contentType: 'application/json',
      body: JSON.stringify({
        items: Array.from({ length: PAGE_SIZE }, (_, index) => ({
          ...tender,
          id: String(offset + index).padStart(32, '0'),
          code: `SYNTH-${offset + index}`,
          title: `Синтетична закупівля ${offset + index}`,
        })),
        dataset_id: DATASET,
        meta,
        has_more: next < TOTAL_ROWS,
        next_cursor: next < TOTAL_ROWS ? String(next) : null,
      }),
    })
  })
  const session = await context.newCDPSession(page)
  await session.send('Performance.enable')
  const started = performance.now()
  await page.goto('/tenders')
  await expect(page.locator('li[data-index="0"]')).toBeVisible()
  const firstRenderMs = performance.now() - started
  const before = await heapMetrics(session)
  const region = page.getByRole('region', { name: 'Список процедур, прокручується' })
  let maxRendered = 0
  await expect
    .poll(async () => {
      await region.evaluate((element) => {
        element.scrollTop = element.scrollHeight
      })
      maxRendered = Math.max(maxRendered, await page.locator('li[data-index]').count())
      return page.locator(`li[data-index="${TOTAL_ROWS - 1}"]`).count()
    })
    .toBe(1)
  expect(servedPages.size).toBe(TOTAL_ROWS / PAGE_SIZE)
  expect(maxRendered).toBeLessThan(MAX_RENDERED_ROWS)
  const loaded = await heapMetrics(session)

  const interactionsMs: number[] = []
  for (let sample = 0; sample < INTERACTION_SAMPLES; sample += 1) {
    const atStart = sample % 2 === 0
    const expectedIndex = atStart ? 0 : TOTAL_ROWS - 1
    const began = performance.now()
    await region.evaluate((element, top) => {
      element.scrollTop = top ? 0 : element.scrollHeight
    }, atStart)
    await expect(page.locator(`li[data-index="${expectedIndex}"]`)).toBeVisible()
    interactionsMs.push(performance.now() - began)
    maxRendered = Math.max(maxRendered, await page.locator('li[data-index]').count())
  }
  expect(maxRendered).toBeLessThan(MAX_RENDERED_ROWS)
  const final = await heapMetrics(session)
  await session.detach()
  await testInfo.attach('virtualization-metrics', {
    contentType: 'application/json',
    body: JSON.stringify({
      source: 'synthetic fixture',
      loaded_rows: TOTAL_ROWS,
      page_size: PAGE_SIZE,
      pages_read: servedPages.size,
      max_rendered_rows: maxRendered,
      first_render_ms: firstRenderMs,
      scroll_to_expected_dom_ms: interactionsMs,
      timing_scope: 'automation round trip until the expected virtual row is visible; not browser INP',
      heap_after_first_page: before,
      heap_after_all_pages: loaded,
      heap_after_interactions: final,
    }),
  })
})
