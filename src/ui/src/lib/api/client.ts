import createClient from 'openapi-fetch'
import type { paths } from './schema'
import { getCsrfToken, resetCsrfToken } from './csrf'
import { stampRequest, stampResponse } from '../session-epoch'

export const api = createClient<paths>({
  // Абсолютна same-origin адреса: конструктор Request не приймає відносні шляхи поза браузером.
  baseUrl: globalThis.location?.origin ?? '/',
  credentials: 'same-origin',
  headers: { Accept: 'application/json' },
  // Пошук fetch відкладено до запиту, щоб тести могли підмінити глобальний fetch.
  fetch: (request) => globalThis.fetch(request),
})

// Усі записи (включно з pre-auth) несуть CSRF-токен; читання його не потребують.
api.use({
  async onRequest({ request }) {
    stampRequest(request)
    if (request.method !== 'GET') {
      request.headers.set('X-CSRF-Token', await getCsrfToken())
    }
    return request
  },
  // Після 403 токен могли прив'язати до іншої сесії; наступний запис отримає новий.
  async onResponse({ request, response }) {
    stampResponse(request, response)
    if (response.status === 403) resetCsrfToken()
    return response
  },
})
