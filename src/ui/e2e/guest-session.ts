import type { Page } from '@playwright/test'

/** Гостьова сесія: API відповідає 401 на /me, як реальний бекенд без входу. */
export async function mockGuestSession(page: Page): Promise<void> {
  await page.route('**/api/v1/me', (route) =>
    route.fulfill({
      status: 401,
      contentType: 'application/json',
      body: JSON.stringify({
        code: 'session_required',
        message: 'Потрібен вхід',
        details: [],
        correlation_id: 'e2e',
      }),
    }),
  )
}
