import { expect, test } from '@playwright/test'
import { TENDER, installServer, signIn } from './support/workspace-server'

// Основний сценарій приймання: вхід → огляд → стрічка → картка → вердикт → мої перевірки.
// Виконується у Chromium, Firefox і WebKit; сервер синтетичний із власниками, реального бекенду немає.
test('від входу до збереженого вердикту й повернення до нього в «Моїх перевірках»', async ({ page, context }) => {
  const server = await installServer(context, null)

  await page.goto('/dashboard')
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await signIn(page, 'a@example.test')
  await expect(page).toHaveURL(/\/dashboard$/)
  await expect(page.getByText('Завершені процедури').first()).toBeVisible()

  await page.getByRole('link', { name: 'Процедури', exact: true }).first().click()
  await expect(page).toHaveURL(/\/tenders$/)
  await page.getByRole('button', { name: 'Деталі: SYNTH-1', exact: true }).click()
  const drawer = page.getByRole('dialog', { name: 'Деталі процедури' })
  await expect(drawer).toBeVisible()
  await drawer.getByRole('link', { name: 'Відкрити повну картку' }).click()
  await expect(page).toHaveURL(new RegExp(`/tenders/${TENDER}$`))

  const aside = page.getByRole('complementary', { name: 'Моя перевірка' })
  await aside.getByRole('button', { name: 'Почати перевірку' }).click()
  await expect(aside.getByRole('heading', { name: 'Робочий стан' })).toBeVisible()
  await aside.getByRole('radio', { name: 'Ризик не підтверджено' }).check()
  await aside.getByLabel('Тема перевірки').selectOption('competition')
  await aside.getByLabel('Обґрунтування').fill('Сума нижча за поріг, ознак дроблення немає.')
  await aside.getByRole('button', { name: 'Зберегти висновок' }).click()
  await expect(aside.getByText(/Висновок збережено на сервері/)).toBeVisible()
  expect(server.reviews).toHaveLength(1)

  await page.getByRole('link', { name: 'Мої перевірки', exact: true }).first().click()
  await expect(page).toHaveURL(/\/cases$/)
  await page.getByRole('link', { name: 'Синтетична закупівля' }).click()
  await expect(page).toHaveURL(/\/cases\/[^/]+$/)
  await expect(page.getByText('Чинна редакція')).toBeVisible()
  await expect(page.getByText('Сума нижча за поріг, ознак дроблення немає.').first()).toBeVisible()
  await expect(page.getByText(/не є незалежною валідацією моделі/)).toBeVisible()
})

test('аналітика відкривається з навігації після входу й не містить заглушок', async ({ page, context }) => {
  await installServer(context, null)
  await page.goto('/dashboard')
  await expect(page).toHaveURL(/\/login\?returnTo=/)
  await signIn(page, 'a@example.test')
  await expect(page).toHaveURL(/\/dashboard$/)

  await page.getByRole('link', { name: 'Аналітика', exact: true }).first().click()
  await expect(page).toHaveURL(/\/analytics$/)
  await expect(page.getByRole('heading', { level: 1, name: 'Огляд даних' })).toBeVisible()
  await expect(page.getByRole('table', { name: 'Режими розкриття' })).toBeVisible()
  await expect(page.getByText('Розділ готується')).toHaveCount(0)
})
