import { expect, test } from '@playwright/test'
import { readdir, readFile } from 'node:fs/promises'
import { mockGuestSession } from './guest-session'

test('production не містить демо-сторінки або демонстраційних записів', async ({
  page,
}) => {
  await page.goto('/dev/components')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(
    'Сторінку не знайдено',
  )
  await expect(page.getByText('Компоненти · демо')).toHaveCount(0)
  const files = await readdir('dist/assets')
  for (const file of files.filter((name) => name.endsWith('.js'))) {
    const content = await readFile(`dist/assets/${file}`, 'utf8')
    expect(content).not.toContain('Приклад А')
    expect(content).not.toContain('demo-request')
    expect(content).not.toContain('Компоненти Varta')
  }
})

test('production підтримує прямі адреси та вимагає вхід для даних', async ({
  page,
}) => {
  await mockGuestSession(page)
  await page.goto('/tenders')
  await expect(page).toHaveTitle('Varta')
  await expect(page).toHaveURL(/\/login\?returnTo=%2Ftenders$/)
  await expect(
    page.getByRole('heading', { name: 'Увійти до Varta', exact: true }),
  ).toBeVisible()
})
