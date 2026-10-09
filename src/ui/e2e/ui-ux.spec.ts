import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { installServer, json, meta, TENDER } from './support/workspace-server'

test.setTimeout(60_000)

test('карта: області й Київ, клавіатура, вибір у URL, сукупність та мобільна доступність', async ({
  page,
  context,
}, testInfo) => {
  await installServer(context)
  await context.route('**/api/v1/stats/regions?**', (route) => {
    const region = (name: string | null, count: number) => ({
      region: name,
      n_catalog: count,
      n_scored: count / 2,
      n_top_1pct: 1,
      amounts: [],
      money_coverage: { ...meta.coverage, observed: 0, eligible: count, status: 'unknown' },
      exclusions: [],
    })
    return json(route, { data: [region('м. Київ', 800), region(null, 200)], meta })
  })
  await page.goto('/analytics')
  await expect(page.getByRole('meter', { name: 'Покриття карти' })).toHaveAttribute('aria-valuenow', '80')
  await expect(page.getByText(/Ще 200 не нанесено/)).toBeVisible()
  const kyiv = page.getByRole('button', { name: 'м. Київ', exact: true })
  await expect(page.getByRole('group', { name: 'Інтерактивна карта України' }).locator('circle')).toHaveCount(0)
  await kyiv.click()
  await expect(page.getByLabel('Регіон на карті')).toHaveValue('30')
  await kyiv.focus()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/region=30/)
  await expect(page.getByRole('heading', { name: 'м. Київ', exact: true })).toBeVisible()
  await expect(page.getByRole('link', { name: 'До процедур регіону' })).toHaveAttribute(
    'href',
    /region=.*disclosure=mandatory/,
  )
  await page.getByRole('button', { name: 'Усі режими розкриття' }).click()
  await expect(page).toHaveURL(/region=30/)
  await expect(page).toHaveURL(/mode=all/)
  await page.setViewportSize({ width: 360, height: 800 })
  await expect(page.getByLabel('Регіон на карті')).toHaveValue('30')
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  const axe = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(axe.violations.map((item) => item.id)).toEqual([])
  await page
    .locator('section[aria-labelledby="regions-title"]')
    .screenshot({ path: testInfo.outputPath('map-mobile.png') })
})

test('довгі назви замовників: два рядки, точна повна назва й пояснення черги', async ({ page, context }, testInfo) => {
  await installServer(context)
  const name =
    'КОМУНАЛЬНЕ НЕКОМЕРЦІЙНЕ ПІДПРИЄМСТВО "ЦЕНТРАЛЬНА МІСЬКА ЛІКАРНЯ" ' +
    'МІСЬКОЇ ТЕРИТОРІАЛЬНОЇ ГРОМАДИ ІЗЮМСЬКОГО РАЙОНУ ХАРКІВСЬКОЇ ОБЛАСТІ'
  const fittingName = 'Західний міжрегіональний центр з надання безоплатної правничої допомоги'
  await context.route('**/api/v1/buyers?**', (route) =>
    json(route, {
      items: [
        {
          id: '00012345',
          name,
          n_catalog: 1156,
          n_scored: 55,
          n_top_1pct: 14,
          top_share: 0.2545,
          smoothed_top_share: 0.0968,
          top_amounts: [],
        },
        {
          id: '00067890',
          name: fittingName,
          n_catalog: 34945,
          n_scored: 11,
          n_top_1pct: 0,
          top_share: 0,
          smoothed_top_share: null,
          top_amounts: [],
        },
      ],
      next_cursor: null,
      has_more: false,
      dataset_id: meta.dataset_id,
      meta,
    }),
  )
  await page.goto('/buyers?population=catalog')
  await page.evaluate(() => document.fonts.ready)
  await expect(page.getByRole('button', { name: 'Показати повну назву' })).toHaveCount(1)
  const fittingRow = page.getByRole('row').filter({ has: page.getByRole('link', { name: fittingName, exact: true }) })
  await expect(fittingRow.getByRole('button')).toHaveCount(0)
  const link = page.getByRole('link', { name, exact: true })
  const collapsedHeight = (await link.boundingBox())?.height ?? 0
  expect(collapsedHeight).toBeGreaterThan(0)
  await page.screenshot({ path: testInfo.outputPath('buyers-compact.png') })
  await page.getByRole('button', { name: 'Показати повну назву' }).click()
  expect((await link.boundingBox())?.height).toBeGreaterThan(collapsedHeight)
  await page.getByRole('button', { name: 'Повні назви', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Згорнути назву' })).toHaveCount(0)
  await page.getByText('Як формується черга').click()
  await expect(page.getByText(/кілька випадкових збігів/)).toBeVisible()
  const intro = page.getByText(/Замовники впорядковані за часткою/)
  const explanation = page.getByText(/кілька випадкових збігів/)
  const introBox = await intro.boundingBox()
  const explanationBox = await explanation.boundingBox()
  expect(explanationBox?.x).toBe(introBox?.x)
  expect(explanationBox?.width).toBe(introBox?.width)
  await page.setViewportSize({ width: 360, height: 800 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.screenshot({ path: testInfo.outputPath('buyers-mobile.png') })
  const axe = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(axe.violations.map((item) => item.id)).toEqual([])
})

test('дашборд згортає лише обрізані назви замовників', async ({ page, context }, testInfo) => {
  await installServer(context)
  const name = 'КОМУНАЛЬНЕ НЕКОМЕРЦІЙНЕ ПІДПРИЄМСТВО «ЦЕНТРАЛЬНА МІСЬКА ЛІКАРНЯ» '.repeat(4).trim()
  await context.route('**/api/v1/buyers?**', (route) =>
    json(route, {
      items: [
        {
          id: '00012345',
          name,
          n_catalog: 100,
          n_scored: 50,
          n_top_1pct: 1,
          top_share: 0.02,
          smoothed_top_share: 0.015,
          top_amounts: [],
        },
      ],
      next_cursor: null,
      has_more: false,
      dataset_id: meta.dataset_id,
      meta,
    }),
  )
  await page.goto('/dashboard')
  const section = page.getByRole('region', { name: 'Замовники для перевірки' })
  const link = section.getByRole('link', { name, exact: true })
  await expect(section.getByRole('button', { name: 'Показати повну назву' })).toBeVisible()
  const compactHeight = (await link.boundingBox())!.height
  await section.screenshot({ path: testInfo.outputPath('dashboard-buyers.png') })
  await section.getByRole('button', { name: 'Показати повну назву' }).click()
  expect((await link.boundingBox())!.height).toBeGreaterThan(compactHeight)
  await section.getByRole('button', { name: 'Згорнути назву' }).click()
  await expect(section.getByRole('button', { name: 'Показати повну назву' })).toBeVisible()
  expect((await link.boundingBox())!.height).toBe(compactHeight)
})

test('рамка фокуса пошуку вміщується в діалог на широкому й мобільному екранах', async ({
  page,
  context,
}, testInfo) => {
  await installServer(context)
  await page.goto('/dashboard')
  for (const width of [1440, 360]) {
    await page.setViewportSize({ width, height: 900 })
    await page.getByRole('button', { name: 'Пошук', exact: true }).click()
    const dialog = page.getByRole('dialog', { name: 'Пошук' })
    const input = dialog.getByRole('searchbox', { name: 'Запит' })
    await expect(input).toBeFocused()
    const fits = await input.evaluate((node) => {
      const field = node.getBoundingClientRect()
      const clip = node.parentElement!.parentElement!.getBoundingClientRect()
      const style = getComputedStyle(node)
      const ring = parseFloat(style.outlineWidth) + parseFloat(style.outlineOffset)
      return field.left - ring >= clip.left && field.right + ring <= clip.right
    })
    expect(fits).toBe(true)
    await dialog.screenshot({ path: testInfo.outputPath(`search-focus-${width}.png`) })
    await page.keyboard.press('Escape')
  }
})

test('видалення: скасування зберігає перевірку, підтвердження прибирає її з панелі й списку', async ({
  page,
  context,
}) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)
  await page.getByRole('button', { name: 'Почати перевірку' }).click()
  await page.getByRole('button', { name: 'Видалити перевірку', exact: true }).click()
  await page.getByRole('button', { name: 'Скасувати', exact: true }).click()
  expect(server.cases).toHaveLength(1)
  await page.goto('/cases')
  await page.setViewportSize({ width: 360, height: 800 })
  await page.getByRole('button', { name: 'Видалити перевірку', exact: true }).click()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  const axe = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(axe.violations.map((item) => item.id)).toEqual([])
  await page.getByRole('dialog').getByRole('button', { name: 'Видалити перевірку', exact: true }).click()
  await expect(page.getByText('Перевірок поки немає')).toBeVisible()
  expect(server.cases).toHaveLength(0)
  await page.goto(`/tenders/${TENDER}`)
  await expect(page.getByRole('button', { name: 'Почати перевірку' })).toBeVisible()
})
