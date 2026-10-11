import { expect, test, type Browser, type Page } from '@playwright/test'
import { waitForLoginCode } from '../support/testmail'

const CODE_WAIT_MS = 60_000
// Годинник виконавця й Testmail можуть розходитися; запас додається до початку вікна пошуку листа.
const CLOCK_SKEW_MS = 5_000
const REASON = 'Приймальна перевірка розгорнутого релізу: ознак дроблення немає.'

function requireEnv(name: string): string {
  const value = process.env[name]
  if (!value) throw new Error(`Deployed acceptance requires ${name}`)
  return value
}

/** Збирає повідомлення консолі про порушення CSP; перевіряється після кожного етапу. */
function watchCspViolations(page: Page): string[] {
  const violations: string[] = []
  page.on('console', (message) => {
    if (message.text().includes('Content Security Policy')) violations.push(message.text())
  })
  return violations
}

async function signInWithMailbox(page: Page, address: string, tag: string): Promise<void> {
  await page.getByLabel('Електронна пошта').fill(address)
  const since = Date.now() - CLOCK_SKEW_MS
  await page.getByRole('button', { name: 'Надіслати код' }).click()
  const code = await waitForLoginCode({
    apiKey: requireEnv('TESTMAIL_API_KEY'),
    namespace: requireEnv('TESTMAIL_NAMESPACE'),
    tag,
    since,
    timeoutMs: CODE_WAIT_MS,
  })
  await page.getByLabel('Код із листа').fill(code)
  await page.getByRole('button', { name: 'Увійти' }).click()
  await page.waitForURL(/\/(dashboard|onboarding)(\?.*)?$/)
  if (/\/onboarding/.test(page.url())) {
    await page.getByRole('button', { name: 'Пропустити' }).click()
    await expect(page).not.toHaveURL(/\/onboarding/)
  }
}

async function removeOwnCases(page: Page): Promise<void> {
  const listing = await page.request.get('/api/v1/cases')
  expect(listing.status()).toBe(200)
  const { items } = (await listing.json()) as { items: { id: string; revision: number }[] }
  if (items.length === 0) return
  const csrf = (await (await page.request.get('/api/v1/auth/csrf')).json()) as { csrf_token: string }
  const origin = new URL(page.url()).origin
  for (const item of items) {
    const response = await page.request.delete(`/api/v1/cases/${item.id}`, {
      headers: { Origin: origin, 'X-CSRF-Token': csrf.csrf_token, 'If-Match': `"${item.revision}"` },
    })
    expect(response.status()).toBe(204)
  }
}

async function signOut(page: Page): Promise<void> {
  await page.getByRole('button', { name: 'Вийти', exact: true }).first().click()
  const discard = page.getByRole('button', { name: 'Вийти без збереження' })
  if (await discard.isVisible()) await discard.click()
  await expect(page).toHaveURL(/\/login/)
}

async function openSecondUser(browser: Browser, baseURL: string) {
  const context = await browser.newContext({ baseURL, viewport: { width: 1440, height: 1000 } })
  return { context, page: await context.newPage() }
}

test('розгорнутий реліз: два користувачі, ізоляція перевірок і заголовки безпеки', async ({
  page,
  browser,
  baseURL,
}) => {
  if (!baseURL) throw new Error('baseURL is supplied by playwright.deployed.config.ts')
  const namespace = requireEnv('TESTMAIL_NAMESPACE')
  // Скриньки сталі, бо кожна адреса має бути в allowlist сервера; нові листи відбираються за часом запиту коду.
  const tagA = process.env.TESTMAIL_TAG_A ?? 'varta-a'
  const tagB = process.env.TESTMAIL_TAG_B ?? 'varta-b'
  const cspA = watchCspViolations(page)

  await test.step('заголовки безпеки на головній сторінці', async () => {
    const response = await page.goto('/')
    expect(response, 'The document response must be available').not.toBeNull()
    const headers = response!.headers()
    expect(headers['content-security-policy'], 'Content-Security-Policy header').toBeTruthy()
    expect(headers['strict-transport-security'], 'Strict-Transport-Security header').toBeTruthy()
    await expect(page).toHaveURL(/\/login\?returnTo=/)
  })

  await test.step('A: вхід за кодом із листа', async () => {
    await signInWithMailbox(page, `${namespace}.${tagA}@inbox.testmail.app`, tagA)
    // Повторний прогін починає з чистого робочого простору користувача
    await removeOwnCases(page)
  })

  let caseId = ''
  await test.step('A: від списку процедур до збереженого висновку', async () => {
    await page.goto('/tenders?category=works')
    const rows = page.getByRole('button', { name: /^Деталі: / })
    await expect(page.getByText('Сховище тимчасово недоступне', { exact: true })).toHaveCount(0)
    // Порожня вибірка провалює приймання: інакше ізоляція користувачів лишилася б неперевіреною
    await expect(rows.first(), 'Стенд має повернути процедури для фільтра category=works').toBeVisible({
      timeout: 30_000,
    })

    await rows.first().click()
    const drawer = page.getByRole('dialog', { name: 'Деталі процедури' })
    await expect(drawer).toBeVisible()
    await drawer.getByRole('link', { name: 'Відкрити повну картку' }).click()
    await expect(page).toHaveURL(/\/tenders\/[^/]+$/)

    const aside = page.getByRole('complementary', { name: 'Моя перевірка' })
    await aside.getByRole('button', { name: 'Почати перевірку' }).click()
    await expect(aside.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()
    await aside.getByRole('radio', { name: 'Ризик не підтверджено' }).check()
    await aside.getByLabel('Тема перевірки').selectOption('competition')
    await aside.getByLabel('Обґрунтування').fill(REASON)
    await aside.getByRole('button', { name: 'Зберегти висновок' }).click()
    await expect(aside.getByText(/Висновок збережено на сервері/)).toBeVisible()
  })

  await test.step('A: перевірка переживає перезавантаження', async () => {
    await page.getByRole('link', { name: 'Мої перевірки', exact: true }).first().click()
    await expect(page).toHaveURL(/\/cases$/)
    const link = page.locator('a[href^="/cases/"]').first()
    const href = await link.getAttribute('href')
    caseId = /^\/cases\/([^/]+)$/.exec(href ?? '')?.[1] ?? ''
    expect(caseId, 'The saved case must be listed').not.toBe('')
    await link.click()
    await expect(page).toHaveURL(new RegExp(`/cases/${caseId}$`))
    await page.reload()
    await expect(page.getByText('Чинна редакція')).toBeVisible()
    await expect(page.getByText(REASON).first()).toBeVisible()
  })
  expect.soft(cspA, 'CSP violations seen by user A').toEqual([])

  const second = await openSecondUser(browser, baseURL)
  try {
    const cspB = watchCspViolations(second.page)

    await test.step('B: окремий вхід з іншою адресою', async () => {
      await second.page.goto('/dashboard')
      await expect(second.page).toHaveURL(/\/login\?returnTo=/)
      await signInWithMailbox(second.page, `${namespace}.${tagB}@inbox.testmail.app`, tagB)
    })

    await test.step('B: перевірка A недоступна напряму', async () => {
      const response = await second.page.request.get(`/api/v1/cases/${caseId}`)
      expect(response.status()).toBe(404)
    })

    await test.step('B: перевірки A немає у власному списку', async () => {
      const [listing] = await Promise.all([
        second.page.waitForResponse(
          (response) => new URL(response.url()).pathname === '/api/v1/cases' && response.request().method() === 'GET',
        ),
        second.page.goto('/cases'),
      ])
      expect(listing.status()).toBe(200)
      const body = (await listing.json()) as { items: { id: string }[] }
      expect(body.items.map((item) => item.id)).not.toContain(caseId)
      await expect(second.page.locator(`a[href="/cases/${caseId}"]`)).toHaveCount(0)
    })
    expect.soft(cspB, 'CSP violations seen by user B').toEqual([])

    await test.step('прибирання перевірок тестового користувача', async () => {
      await removeOwnCases(page)
    })

    await test.step('вихід обох користувачів', async () => {
      await signOut(second.page)
      await signOut(page)
    })
  } finally {
    await second.context.close()
  }
  expect.soft(cspA, 'CSP violations seen by user A').toEqual([])
})
