import { epochOfResponse } from '../session-epoch'
import type { components } from './schema'

type ErrorBody = components['schemas']['ErrorResponse']

/** Помилка API зі стабільним кодом; текст і внутрішні деталі сюди не потрапляють. */
export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly correlationId: string | null,
    readonly retryAfterSeconds: number | null,
    readonly fields: readonly string[] = [],
    readonly epoch?: number,
  ) {
    super(code)
    this.name = 'ApiFailure'
  }
}

export function toApiFailure(response: Response, error: unknown): ApiFailure {
  const body: Partial<ErrorBody> = typeof error === 'object' && error !== null ? error : {}
  const retryAfter = Number(response.headers.get('Retry-After'))
  return new ApiFailure(
    response.status,
    typeof body.code === 'string' ? body.code : 'unknown',
    typeof body.correlation_id === 'string' ? body.correlation_id : null,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : null,
    Array.isArray(body.details)
      ? body.details.flatMap((detail) => (typeof detail?.field === 'string' ? [detail.field] : []))
      : [],
    epochOfResponse(response),
  )
}

/** Повертає дані успішної відповіді або кидає ApiFailure. */
export function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): T {
  if (result.error !== undefined || result.data === undefined) {
    throw toApiFailure(result.response, result.error)
  }
  return result.data
}

/** 409 revision_conflict: запис змінено після того, як його було прочитано. */
export function isRevisionConflict(error: unknown): boolean {
  return error instanceof ApiFailure && error.code === 'revision_conflict'
}

/** 503 dataset_unavailable: публікації даних ще немає (не збій сховища). */
export function isDatasetUnpublished(error: unknown): boolean {
  return error instanceof ApiFailure && error.status === 503 && error.code === 'dataset_unavailable'
}

/** Інший 503: сховище тимчасово недоступне, дані за цим кодом не відсутні. */
export function isStorageUnavailable(error: unknown): boolean {
  return error instanceof ApiFailure && error.status === 503 && error.code !== 'dataset_unavailable'
}
