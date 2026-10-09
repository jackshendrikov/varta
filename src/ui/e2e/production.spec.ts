import { expect, test } from '@playwright/test'
import { mockGuestSession } from './guest-session'

test('production підтримує прямі адреси та вимагає вхід для даних', async ({ page }) => {
  await mockGuestSession(page)
  await page.goto('/tenders')
  await expect(page).toHaveTitle('Varta')
  await expect(page).toHaveURL(/\/login\?returnTo=%2Ftenders$/)
  await expect(page.getByRole('heading', { name: 'Увійти до Varta', exact: true })).toBeVisible()
})
