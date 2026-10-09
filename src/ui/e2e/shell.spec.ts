import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '@playwright/test'
import { mockGuestSession } from './guest-session'

test('адаптивна оболонка та доступність', async ({ page }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))
  await page.goto('/methodology')
  await expect(page).toHaveTitle('Varta')
  await expect(page.locator('html')).toHaveAttribute('lang', 'uk')
  await page.evaluate(() => document.fonts.ready)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']).analyze()
  expect(result.violations).toEqual([])
  await page.screenshot({
    path: testInfo.outputPath('methodology.png'),
    fullPage: true,
  })
  expect(errors).toEqual([])
})

test('клавіатурний перехід до вмісту зберігає адресу', async ({ page }) => {
  await page.goto('/methodology')
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'Перейти до вмісту' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('main')).toBeFocused()
  await expect(page).toHaveURL(/\/methodology$/)
})

test('меню доступне та керується клавіатурою', async ({ page }, testInfo) => {
  await mockGuestSession(page)
  await page.goto('/methodology')
  if (testInfo.project.name === 'mobile') {
    const trigger = page.getByRole('button', { name: 'Відкрити меню' })
    await trigger.click()
    const dialog = page.getByRole('dialog')
    await expect(dialog).toBeVisible()
    const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()
    expect(result.violations).toEqual([])
    for (let i = 0; i < 12; i++) {
      await page.keyboard.press('Tab')
      expect(await dialog.evaluate((node) => node.contains(document.activeElement))).toBe(true)
    }
    await page.keyboard.press('Escape')
    await expect(trigger).toBeFocused()
    await trigger.click()
    await dialog.getByRole('link', { name: 'Як працює Varta', exact: true }).click()
    await expect(dialog).toHaveCount(0)
    await expect(page.getByRole('heading', { level: 1 })).toHaveText('Дані зрозумілі. Перевірки обґрунтовані.')
    await expect(page.getByRole('main')).toBeFocused()
    await trigger.click()
    await dialog.getByRole('link', { name: 'Varta - головна' }).click()
    await expect(dialog).toHaveCount(0)
    // Гість із головної потрапляє на вхід, а не на захищений огляд.
    await expect(page).toHaveURL(/\/login\?returnTo=/)
    await expect(page.getByRole('heading', { name: 'Увійти до Varta' })).toBeVisible()
    await expect(page.getByRole('navigation')).toHaveCount(0)
  } else {
    const collapse = page.getByRole('button', { name: 'Згорнути меню' })
    await collapse.focus()
    await page.keyboard.press('Enter')
    await expect(page.getByRole('button', { name: 'Розгорнути меню' })).toHaveAttribute('aria-expanded', 'false')
    await page.reload()
    await expect(page.getByRole('button', { name: 'Розгорнути меню' })).toBeVisible()
    // Інший маршрут змінює адресу, тому фокус переходить на main.
    await page.getByRole('link', { name: 'Замовники', exact: true }).click()
    await expect(page).toHaveURL(/\/login\?returnTo=/)
    await expect(page.getByRole('heading', { name: 'Увійти до Varta' })).toBeVisible()
    await expect(page.getByRole('navigation')).toHaveCount(0)
    await page.screenshot({ path: testInfo.outputPath('collapsed.png') })
  }
})

test('демо явно позначено, дії працюють, графік має таблицю', async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/dev/components')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Компоненти Varta')
  await expect(page.getByText('Демонстраційні дані.', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Основна дія' }).click()
  await expect(page.getByText('Демонстраційну дію виконано.')).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(1)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  expect((await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()).violations).toEqual([])
  await page.screenshot({
    path: testInfo.outputPath('components.png'),
    fullPage: true,
  })
})
