import type { components } from './schema'
import { ApiFailure, toApiFailure } from './errors'

type CsrfResponse = components['schemas']['CsrfResponse']

const REFRESH_MARGIN_MS = 30_000

// Токен зберігається лише в пам'яті вкладки, не в localStorage.
let cached: { token: string; expiresAt: number } | null = null
let pending: Promise<string> | null = null
let generation = Symbol()

/** Повертає чинний CSRF-токен, оновлюючи його до завершення строку дії. */
export function getCsrfToken(): Promise<string> {
  if (cached && cached.expiresAt - REFRESH_MARGIN_MS > Date.now()) {
    return Promise.resolve(cached.token)
  }
  const current = generation
  pending ??= fetchCsrfToken(current).finally(() => {
    if (current === generation) pending = null
  })
  return pending
}

/** Скидає токен після входу, виходу або відповіді 403. */
export function resetCsrfToken() {
  cached = null
  pending = null
  generation = Symbol()
}

async function fetchCsrfToken(current: symbol): Promise<string> {
  const response = await fetch('/api/v1/auth/csrf', {
    credentials: 'same-origin',
    cache: 'no-store',
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) throw toApiFailure(response, await readJson(response))
  const body = (await response.json()) as CsrfResponse
  if (current !== generation) throw new ApiFailure(403, 'csrf_invalid', null, null)
  cached = {
    token: body.csrf_token,
    expiresAt: Date.parse(body.expires_at),
  }
  return body.csrf_token
}

async function readJson(response: Response): Promise<unknown> {
  try {
    return await response.json()
  } catch {
    return null
  }
}
