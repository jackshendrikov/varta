/** Спільні помічники для заглушок fetch у тестах приватного робочого простору. */
export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

export function failure(code: string, status: number): Response {
  return json({ code, message: '', details: [], correlation_id: 'test' }, status)
}

export function csrfResponse(): Response {
  return json({ csrf_token: 'synthetic', expires_at: new Date(Date.now() + 600_000).toISOString() })
}

/** Приводить виклик fetch до Request, як це робить openapi-fetch. */
export function requestOf(input: RequestInfo | URL, init?: RequestInit): Request {
  return input instanceof Request ? input : new Request(new URL(String(input), 'http://localhost'), init)
}

export const OWNER = { id: 'user-a', email: 'a@example.test', onboarding_completed: true, preferences_revision: 0 }

/** Мінімальний case із знімком процедури; решта полів не потрібна інтерфейсу. */
export function makeCase(overrides: Record<string, unknown> = {}) {
  return {
    id: '00000000-0000-4000-8000-000000000001',
    tender_id: 'tender-1',
    dataset_id: 'dataset-1',
    status: 'saved',
    note: '',
    revision: 0,
    updated_at: '2026-10-01T10:00:00Z',
    evidence_snapshot: {
      tender_code: 'SYNTH-1',
      score: '0.37',
      model_id: 'additive_context_audit_history',
      model_artifact_sha256: 'a'.repeat(64),
      artifact: {
        tender: {
          id: 'tender-1',
          code: 'SYNTH-1',
          title: 'Синтетична закупівля',
          buyer: { id: '00012345', name: 'Синтетичний замовник' },
          regime_date: '2024-03-01',
          cpv: '09130',
        },
      },
    },
    ...overrides,
  }
}
