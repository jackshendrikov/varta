import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { App } from './app'

beforeEach(() => {
  localStorage.clear()
  vi.spyOn(window, 'scrollTo').mockImplementation(() => undefined)
})

function renderApp(path = '/dashboard') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  )
}

describe('оболонка Varta', () => {
  it('показує стан готовності без вигаданих даних', () => {
    renderApp()
    expect(
      screen.getByRole('heading', { level: 1, name: 'Огляд' }),
    ).toBeVisible()
    expect(screen.getByText('Розділ готується до роботи')).toBeVisible()
    expect(screen.queryByText('Демонстраційні дані.')).not.toBeInTheDocument()
  })

  it('зберігає згортання меню та назви посилань', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.click(screen.getByRole('button', { name: 'Згорнути меню' }))
    expect(localStorage.getItem('varta.sidebar.collapsed')).toBe('true')
    expect(
      screen.getByRole('button', { name: 'Розгорнути меню' }),
    ).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByRole('link', { name: 'Процедури' })).toHaveAttribute(
      'href',
      '/tenders',
    )
  })

  it('працює, коли сховище налаштувань заборонене', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new DOMException('Blocked', 'SecurityError')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('Blocked', 'SecurityError')
    })
    renderApp()
    fireEvent.click(screen.getByRole('button', { name: 'Згорнути меню' }))
    expect(
      screen.getByRole('button', { name: 'Розгорнути меню' }),
    ).toBeInTheDocument()
  })

  it('переносить фокус після переходу без втрати маршруту', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.click(screen.getByRole('link', { name: 'Процедури' }))
    expect(
      screen.getByRole('heading', { level: 1, name: 'Процедури' }),
    ).toBeVisible()
    expect(screen.getByRole('main')).toHaveFocus()
    await user.click(screen.getByRole('link', { name: 'Перейти до вмісту' }))
    expect(screen.getByRole('main')).toHaveFocus()
    expect(
      screen.getByRole('heading', { level: 1, name: 'Процедури' }),
    ).toBeVisible()
  })

  it('пояснює невідомий маршрут', () => {
    renderApp('/does-not-exist')
    expect(
      screen.getByRole('heading', { level: 1, name: 'Сторінку не знайдено' }),
    ).toBeVisible()
  })
})
