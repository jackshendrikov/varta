import type { components } from './schema'

type ErrorBody = components['schemas']['ErrorResponse']

/** Помилка API зі стабільним кодом; текст і внутрішні деталі сюди не потрапляють. */
export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly correlationId: string | null,
    readonly retryAfterSeconds: number | null,
  ) {
    super(code)
    this.name = 'ApiFailure'
  }
}

export function toApiFailure(response: Response, error: unknown): ApiFailure {
  const body: Partial<ErrorBody> =
    typeof error === 'object' && error !== null ? error : {}
  const retryAfter = Number(response.headers.get('Retry-After'))
  return new ApiFailure(
    response.status,
    typeof body.code === 'string' ? body.code : 'unknown',
    typeof body.correlation_id === 'string' ? body.correlation_id : null,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : null,
  )
}

/** Повертає дані успішної відповіді або кидає ApiFailure. */
export function unwrap<T>(result: {
  data?: T
  error?: unknown
  response: Response
}): T {
  if (result.error !== undefined || result.data === undefined) {
    throw toApiFailure(result.response, result.error)
  }
  return result.data
}
