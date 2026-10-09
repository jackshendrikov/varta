import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '@playwright/test'
import { installServer } from './support/workspace-server'

const AXE_TAGS = ['wcag2a', 'wcag2aa', 'wcag22aa']

test('аналітика: ключові числа, місяці з розривами, CPV і режими розкриття з таблицями', async ({ page, context }) => {
  await installServer(context)
  await page.goto('/analytics')

  await expect(page.getByRole('heading', { level: 1, name: 'Огляд даних' })).toBeVisible()
  await expect(page.getByText('Розділ готується')).toHaveCount(0)
  await expect(page.getByText('Частка не визначена')).toHaveCount(0)
  await expect(page.getByText(/Відома для 900 із 1\s000 процедур/)).toBeVisible()

  // 48 місяців періоду + заголовок; місяць без запису не дорівнює нулю.
  const months = page.getByRole('table', { name: 'Процедури по місяцях' })
  await expect(months.getByRole('row')).toHaveCount(49)
  await expect(months.getByText('Немає запису').first()).toBeVisible()
  await expect(months.getByText('0', { exact: true })).toHaveCount(0)
  await expect(page.getByRole('img', { name: /Кількість завершених процедур по місяцях/ })).toBeVisible()

  // Усі сторінки CPV завантажено, найбільший розділ першим.
  const cpv = page.getByRole('table', { name: 'Розділи CPV' })
  await expect(cpv.getByRole('row')).toHaveCount(3)
  await expect(cpv.getByRole('row').nth(1)).toContainText('33')
  await expect(page.getByText(/частки не складаються в підсумок/)).toBeVisible()

  await expect(page.getByRole('table', { name: 'Режими розкриття' })).toContainText('Відкладено законом')
  await expect(page.getByText('Дата побудови знімка')).toBeVisible()
  await expect(page.getByText('Джерела перевірено станом на')).toHaveCount(0)

  // Режим «усі» додає цензурований місяць відкладеного розкриття.
  await page.getByRole('button', { name: 'Усі режими розкриття' }).click()
  await expect(page).toHaveURL(/mode=all/)
  await expect(
    page.getByRole('table', { name: 'Процедури по місяцях' }).getByText('Неповні дані').first(),
  ).toBeVisible()
})

test('аналітика керується клавіатурою: Tab доходить до перемикача й таблиць, Enter перемикає сукупність', async ({
  page,
  context,
}) => {
  await installServer(context)
  await page.goto('/analytics')
  await expect(page.getByRole('table', { name: 'Процедури по місяцях' })).toBeVisible()

  const mode = page.getByRole('button', { name: 'Усі режими розкриття' })
  for (let step = 0; step < 40 && !(await mode.evaluate((node) => node === document.activeElement)); step += 1) {
    await page.keyboard.press('Tab')
  }
  await expect(mode).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(mode).toHaveAttribute('aria-pressed', 'true')

  // Прокручувані таблиці також досяжні клавішею Tab.
  const region = page.getByRole('region', { name: 'Розділи CPV, таблиця' })
  for (let step = 0; step < 80 && !(await region.evaluate((node) => node === document.activeElement)); step += 1) {
    await page.keyboard.press('Tab')
  }
  await expect(region).toBeFocused()
})

test('reduced-motion вимикає анімації, а без нього вони лишаються', async ({ page, context }) => {
  await installServer(context)
  await page.goto('/analytics')
  await expect(page.getByRole('table', { name: 'Розділи CPV' })).toBeVisible()

  // Той самий клас, що й у скелетона: перевіряється глобальне правило, а не відсутність анімацій на сторінці.
  const animationOf = () =>
    page.evaluate(() => {
      const node = document.createElement('div')
      node.className = 'animate-pulse'
      document.body.append(node)
      const name = getComputedStyle(node).animationName
      node.remove()
      return name
    })
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  expect(await animationOf()).not.toBe('none')
  await page.emulateMedia({ reducedMotion: 'reduce' })
  expect(await animationOf()).toBe('none')
})

test('аналітика й методика на 360 px: без горизонтального прокручування й без порушень доступності', async ({
  page,
  context,
}, testInfo) => {
  await installServer(context)
  await page.setViewportSize({ width: 360, height: 800 })

  for (const path of ['/analytics', '/methodology']) {
    await page.goto(path)
    if (path === '/analytics') await expect(page.getByRole('table', { name: 'Розділи CPV' })).toBeVisible()
    else {
      await page.getByText('Версії моделі й даних', { exact: true }).click()
      await expect(page.getByText('Відбиток артефакта')).toBeVisible()
    }

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    )
    expect(overflow, path).toBeLessThanOrEqual(0)
    if (path === '/analytics') {
      const cards = page.locator('[aria-labelledby="overview-title"] .grid > *')
      await expect(cards).toHaveCount(4)
      const first = await cards.nth(0).boundingBox()
      const second = await cards.nth(1).boundingBox()
      const third = await cards.nth(2).boundingBox()
      expect(first?.y).toBe(second?.y)
      expect(third?.y).toBeGreaterThan(first?.y ?? 0)
    }
    const results = await new AxeBuilder({ page }).withTags(AXE_TAGS).analyze()
    expect(results.violations, path).toEqual([])
    await page.screenshot({ path: testInfo.outputPath(`${path.slice(1)}-mobile.png`), fullPage: true })
  }
})

test('методика для гостя не просить закритих даних і пояснює, де їх знайти', async ({ page, context }) => {
  await installServer(context, null)
  await page.goto('/methodology')

  await expect(page.getByRole('heading', { name: 'Чого Varta не робить і як читати групи' })).toBeVisible()
  await expect(page.getByText(/показуються після входу/)).toBeVisible()
  await expect(page.getByText('Відбиток артефакта')).toHaveCount(0)
  const results = await new AxeBuilder({ page }).withTags(AXE_TAGS).analyze()
  expect(results.violations).toEqual([])
})
