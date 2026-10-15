import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '@playwright/test'
import { TENDER, installServer, signIn } from './support/workspace-server'

test('розгортання перевірки зберігає чернетку та повертає бічну панель', async ({ page, context }) => {
  await installServer(context)
  await page.goto(`/tenders/${TENDER}`)
  const aside = page.getByRole('complementary', { name: 'Моя перевірка' })
  await aside.getByRole('button', { name: 'Почати перевірку' }).click()
  const note = aside.getByLabel('Приватна нотатка')
  await note.fill('Незбережена нотатка')
  const width = (await note.boundingBox())!.width

  const expand = aside.getByRole('button', { name: 'Розгорнути перевірку' })
  const expandBounds = (await expand.boundingBox())!
  const chevronBounds = (await aside
    .getByRole('button', { name: 'Моя перевірка', exact: true })
    .locator('svg')
    .boundingBox())!
  expect(expandBounds.x + expandBounds.width).toBeLessThanOrEqual(chevronBounds.x)
  await expand.click()
  const modal = page.getByRole('dialog', { name: 'Моя перевірка' })
  await expect(modal).toBeVisible()
  await expect(modal).toHaveAttribute('aria-modal', 'true')
  expect((await note.boundingBox())!.width).toBeGreaterThan(width * 2)
  await expect(note).toHaveValue('Незбережена нотатка')
  await note.fill('Нотатка з розгорнутої перевірки')
  await aside.getByLabel('Обґрунтування').fill('Незбережене обґрунтування')

  await modal.getByRole('button', { name: 'Видалити перевірку', exact: true }).click()
  const confirmation = page.getByRole('dialog', { name: 'Видалити перевірку?' })
  await expect(confirmation).toBeVisible()
  await confirmation.getByRole('button', { name: 'Скасувати' }).click()
  await expect(modal).toBeVisible()

  await modal.getByRole('button', { name: 'Згорнути перевірку' }).click()
  await expect(expand).toBeFocused()
  await expect(note).toHaveValue('Нотатка з розгорнутої перевірки')
  await expect(aside.getByLabel('Обґрунтування')).toHaveValue('Незбережене обґрунтування')
  expect((await note.boundingBox())!.width).toBeCloseTo(width, 0)

  await expand.click()
  await page.keyboard.press('Escape')
  await expect(expand).toBeFocused()
  await expect(note).toHaveValue('Нотатка з розгорнутої перевірки')
  await aside.getByRole('button', { name: 'Моя перевірка', exact: true }).click()
  await expect(note).toBeHidden()
  await expect(expand).toBeVisible()
  await expand.click()
  await modal.getByRole('button', { name: 'Згорнути перевірку' }).click()
  await expect(note).toBeHidden()
})

test('два користувачі: власні перевірки, чернетка після простроченої сесії та ізоляція даних', async ({
  page,
  context,
}) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)

  // Початок перевірки: подвійний клік створює один запис.
  const aside = page.getByRole('complementary', { name: 'Моя перевірка' })
  await aside.getByRole('button', { name: 'Почати перевірку' }).dblclick()
  await expect(aside.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()
  expect(server.cases).toHaveLength(1)

  // Нотатка й статус зберігаються лише після відповіді сервера.
  await aside.getByLabel('Статус роботи').selectOption('in_progress')
  await aside.getByLabel('Приватна нотатка').fill('Запитати договір у замовника')
  await aside.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(aside.getByText(/Збережено на сервері/)).toBeVisible()

  // Висновок.
  await aside.getByRole('radio', { name: 'Ризик не підтверджено' }).check()
  await aside.getByLabel('Тема перевірки').selectOption('competition')
  await aside.getByLabel('Обґрунтування').fill('Сума нижча за поріг, ознак дроблення немає.')
  await aside.getByRole('button', { name: 'Зберегти висновок' }).dblclick()
  await expect(aside.getByText(/Висновок збережено на сервері/)).toBeVisible()
  expect(server.posts.reviews).toBe(1)
  await expect(aside.getByText('Чинна редакція')).toBeVisible()

  // Перезавантаження: усе збереглося на сервері.
  await page.reload()
  await expect(aside.getByLabel('Приватна нотатка')).toHaveValue('Запитати договір у замовника')
  await expect(aside.getByRole('heading', { name: 'Виправити висновок' })).toBeVisible()

  // Прострочена сесія: виправлення не губиться при поверненні.
  await aside.getByLabel('Обґрунтування').fill('Виправлено: потрібна додаткова перевірка джерел.')
  server.session = null
  await aside.getByRole('button', { name: 'Зберегти виправлення' }).click()
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await signIn(page, 'a@example.test')
  await expect(page).toHaveURL(new RegExp(`/tenders/${TENDER}$`))
  await expect(aside.getByLabel('Обґрунтування')).toHaveValue('Виправлено: потрібна додаткова перевірка джерел.')
  await aside.getByRole('button', { name: 'Зберегти виправлення' }).click()
  await expect(aside.getByText(/Висновок збережено на сервері/)).toBeVisible()
  expect(server.reviews.filter((entry) => entry.owner === 'a')).toHaveLength(2)

  // Вихід і вхід другого користувача: нічого з даних першого.
  await page.getByRole('button', { name: 'Вийти' }).click()
  await expect(page).toHaveURL(/\/login/)
  await signIn(page, 'b@example.test')
  await page.goto('/cases')
  await expect(page.getByText('Перевірок поки немає')).toBeVisible()
  await expect(page.getByText('Синтетична закупівля')).toHaveCount(0)

  const foreign = server.cases[0]?.item.id
  await page.goto(`/cases/${foreign}`)
  await expect(page.getByText('Перевірку не знайдено')).toBeVisible()
  await expect(page.getByText('Запитати договір')).toHaveCount(0)

  await page.goto(`/tenders/${TENDER}`)
  await expect(aside.getByRole('button', { name: 'Почати перевірку' })).toBeVisible()
  await expect(page.getByText('Виправлено: потрібна')).toHaveCount(0)
})

test('конфлікт редакцій у двох вкладках не губить текст і дозволяє повторити', async ({ page, context }) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)
  const first = page.getByRole('complementary', { name: 'Моя перевірка' })
  await first.getByRole('button', { name: 'Почати перевірку' }).click()
  await expect(first.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()

  const other = await context.newPage()
  await other.goto(`/tenders/${TENDER}`)
  const second = other.getByRole('complementary', { name: 'Моя перевірка' })
  await second.getByLabel('Приватна нотатка').fill('Нотатка з другої вкладки')
  await second.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(second.getByText(/Збережено на сервері/)).toBeVisible()

  await first.getByLabel('Приватна нотатка').fill('Нотатка з першої вкладки')
  await first.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(first.getByText(/змінено в іншій вкладці чи сеансі/)).toBeVisible()
  await expect(first.getByLabel('Приватна нотатка')).toHaveValue('Нотатка з першої вкладки')

  // Після оновлення ревізії той самий текст зберігається.
  await first.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(first.getByText(/Збережено на сервері/)).toBeVisible()
  expect(server.cases[0]?.item.note).toBe('Нотатка з першої вкладки')
})

test('сторінка перевірки на 360 px: без горизонтального прокручування й без порушень доступності', async ({
  page,
  context,
}) => {
  await installServer(context)
  await page.setViewportSize({ width: 360, height: 800 })
  await page.goto(`/tenders/${TENDER}`)

  // На вузькому екрані форма відкривається окремою сторінкою.
  await page.getByRole('button', { name: 'Почати перевірку' }).click()
  await page.getByRole('link', { name: 'Відкрити перевірку' }).click()
  await expect(page).toHaveURL(/\/cases\/[^/]+$/)
  await expect(page.getByRole('heading', { name: 'Ваш висновок' })).toBeVisible()

  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  )
  expect(overflow).toBeLessThanOrEqual(0)
  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag22aa']).analyze()
  expect(results.violations).toEqual([])
})

test('після простроченої сесії чернетка не переходить до іншого користувача', async ({ page, context }) => {
  const server = await installServer(context)
  await page.goto(`/tenders/${TENDER}`)
  const aside = page.getByRole('complementary', { name: 'Моя перевірка' })
  await aside.getByRole('button', { name: 'Почати перевірку' }).click()
  await expect(aside.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()
  await aside.getByLabel('Приватна нотатка').fill('Нотатка першого користувача')
  await aside.getByLabel('Обґрунтування').fill('Незбережене обґрунтування першого')

  // Сесія першого прострочилась, а в тій самій вкладці входить другий.
  server.session = null
  await aside.getByRole('button', { name: 'Зберегти стан і нотатку' }).click()
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await signIn(page, 'b@example.test')
  await expect(page).toHaveURL(new RegExp(`/tenders/${TENDER}$`))

  await expect(aside.getByRole('button', { name: 'Почати перевірку' })).toBeVisible()
  await expect(page.getByText('Нотатка першого користувача')).toHaveCount(0)
  await expect(page.getByText('Незбережене обґрунтування першого')).toHaveCount(0)
})
