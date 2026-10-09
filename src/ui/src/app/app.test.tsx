import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { App } from './app'
import { createQueryClient } from '@/lib/query'

const profile = {
  id: '00000000-0000-4000-8000-000000000001',
  email: 'reader@example.test',
  onboarding_completed: true,
  preferences_revision: 1,
}

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

// Заглушка API: сесія активна лише коли тест передає profile; інші запити повертають порожній список.
function stubApi(session: typeof profile | null) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(input instanceof Request ? input.url : String(input), 'http://localhost')
      if (url.pathname === '/api/v1/me') {
        return session
          ? jsonResponse(session)
          : jsonResponse(
              {
                code: 'session_required',
                message: 'Потрібен вхід',
                details: [],
                correlation_id: 'test',
              },
              401,
            )
      }
      // Методика читає модель і знімок лише після входу; ці тести перевіряють оболонку, а не їх вміст.
      if (url.pathname.startsWith('/api/v1/meta/')) {
        return jsonResponse({ code: 'dataset_unavailable', message: '', details: [], correlation_id: 'test' }, 503)
      }
      if (url.pathname === '/api/v1/tenders') {
        return jsonResponse({
          items: [],
          next_cursor: null,
          has_more: false,
          dataset_id: 'd1',
          meta: null,
        })
      }
      return jsonResponse({
        data: { dimensions: [], supported_filters: {}, supported_sorts: {} },
        meta: null,
      })
    }),
  )
}

beforeEach(() => {
  localStorage.clear()
  vi.spyOn(window, 'scrollTo').mockImplementation(() => undefined)
  stubApi(profile)
})

afterEach(() => {
  vi.unstubAllGlobals()
})

function renderApp(path = '/methodology') {
  return render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('оболонка Varta', () => {
  it('показує довідник без сесії та без вигаданих даних', () => {
    renderApp('/methodology')
    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Дані зрозумілі. Перевірки обґрунтовані.',
      }),
    ).toBeVisible()
    expect(screen.queryByText('Демонстраційні дані.')).not.toBeInTheDocument()
  })

  it('перенаправляє гостя з розділу з даними на вхід', async () => {
    stubApi(null)
    renderApp('/dashboard')
    expect(await screen.findByRole('heading', { level: 1, name: 'Увійти до Varta' })).toBeVisible()
    expect(screen.queryByRole('navigation', { name: 'Основна навігація' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Пошук' })).not.toBeInTheDocument()
  })

  it('зберігає згортання меню та назви посилань', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.click(screen.getByRole('button', { name: 'Згорнути меню' }))
    expect(localStorage.getItem('varta.sidebar.collapsed')).toBe('true')
    expect(screen.getByRole('button', { name: 'Розгорнути меню' })).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByRole('link', { name: 'Процедури' })).toHaveAttribute('href', '/tenders')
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
    expect(screen.getByRole('button', { name: 'Розгорнути меню' })).toBeInTheDocument()
  })

  it('переносить фокус після переходу без втрати маршруту', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.click(screen.getByRole('link', { name: 'Процедури' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'Процедури' })).toBeVisible()
    await waitFor(() => expect(screen.getByRole('main')).toHaveFocus())
    await user.click(screen.getByRole('link', { name: 'Перейти до вмісту' }))
    expect(screen.getByRole('main')).toHaveFocus()
    expect(screen.getByRole('heading', { level: 1, name: 'Процедури' })).toBeVisible()
  })

  it('веде на методологію лише з бічного меню, без дубля у футері', () => {
    renderApp()
    const links = screen.getAllByRole('link').filter((link) => link.getAttribute('href') === '/methodology')
    expect(links).toHaveLength(1)
    expect(
      within(screen.getByRole('navigation', { name: 'Основна навігація' })).getByRole('link', {
        name: 'Як працює Varta',
      }),
    ).toBeVisible()
    expect(within(screen.getByRole('contentinfo')).queryByRole('navigation')).not.toBeInTheDocument()
    expect(screen.queryByText('Про дані')).not.toBeInTheDocument()
    expect(screen.queryByText('Зрозуміти дані')).not.toBeInTheDocument()
  })

  it('показує у футері лише назву сервісу, його призначення, джерело даних і рік, без тексту про бал', () => {
    renderApp()
    const footer = screen.getByRole('contentinfo')
    expect(within(footer).getByText(/аналітика публічних закупівель для громадського контролю/)).toBeVisible()
    expect(within(footer).getByRole('link', { name: /Prozorro/ })).toHaveAttribute('href', 'https://prozorro.gov.ua/')
    expect(within(footer).getByText(`© ${new Date().getFullYear()}`)).toBeVisible()
    expect(within(footer).queryByText(/бал/i)).not.toBeInTheDocument()
  })

  it('не показує підпис бренду в бічному меню', () => {
    renderApp()
    expect(screen.queryByText('Уважність до закупівель')).not.toBeInTheDocument()
  })

  it('пояснює невідомий маршрут', () => {
    renderApp('/does-not-exist')
    expect(screen.getByRole('heading', { level: 1, name: 'Сторінку не знайдено' })).toBeVisible()
  })
})
