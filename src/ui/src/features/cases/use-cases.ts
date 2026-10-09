import { useRef } from 'react'
import {
  queryOptions,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { captureSession, isSameSession } from '@/features/auth/session-guard'
import { ApiFailure, isRevisionConflict, toApiFailure, unwrap } from '@/lib/api/errors'
import { AttemptKey } from '@/lib/api/idempotency'
import type { components } from '@/lib/api/schema'
import { attemptFor, discardDraft, discardDraftIf, draftKey, forgetAttempt } from './draft-store'

export type Case = components['schemas']['Case']
export type CaseStatus = components['schemas']['CaseStatus']
export type Review = components['schemas']['Review']
export type ReviewInput = components['schemas']['ReviewInput']
export type RubricResponse = components['schemas']['RubricResponse']

type CaseChanges = { expectedRevision: number; status?: CaseStatus; note?: string }

const PAGE_SIZE = 50

// Усі ключі приватні: кеш очищується при виході та після 401, а ключ ['me'] їм не належить.
export const caseKeys = {
  all: ['cases'] as const,
  list: (status: CaseStatus | null) => ['cases', 'list', status] as const,
  detail: (id: string) => ['cases', 'detail', id] as const,
  forTender: (tenderId: string, datasetId: string) => ['cases', 'tender', tenderId, datasetId] as const,
  reviews: (id: string) => ['cases', 'reviews', id] as const,
}

/** Словник рубрики незмінний протягом сесії, тому читається один раз. */
export const rubricQuery = queryOptions({
  queryKey: ['cases', 'rubric'],
  queryFn: async () => unwrap(await api.GET('/api/v1/reviews/rubric')),
  staleTime: Infinity,
})

export function useRubric() {
  return useQuery(rubricQuery)
}

/** Черга власних перевірок; зміна статусу змінює ключ, тож курсор не переходить між фільтрами. */
export function useCases(status: CaseStatus | null) {
  const query = useInfiniteQuery({
    queryKey: caseKeys.list(status),
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam }) =>
      unwrap(
        await api.GET('/api/v1/cases', {
          params: { query: { limit: PAGE_SIZE, cursor: pageParam, status } },
        }),
      ),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 0,
  })
  return { ...query, items: query.data?.pages.flatMap((page) => page.items) ?? [] }
}

export function useCase(id: string) {
  return useQuery({
    queryKey: caseKeys.detail(id),
    queryFn: async () => unwrap(await api.GET('/api/v1/cases/{id}', { params: { path: { id } } })),
    staleTime: 0,
  })
}

/** Власний case для процедури в поточній публікації; null, якщо перевірку ще не почато. */
export function useCaseForTender(tenderId: string, datasetId: string) {
  return useQuery({
    queryKey: caseKeys.forTender(tenderId, datasetId),
    queryFn: async (): Promise<Case | null> => {
      const page = unwrap(
        await api.GET('/api/v1/cases', {
          params: { query: { tender_id: tenderId, dataset_id: datasetId, limit: 1 } },
        }),
      )
      return page.items[0] ?? null
    },
    staleTime: 0,
  })
}

export function useReviews(caseId: string) {
  const query = useInfiniteQuery({
    queryKey: caseKeys.reviews(caseId),
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam }) =>
      unwrap(
        await api.GET('/api/v1/cases/{id}/reviews', {
          params: { path: { id: caseId }, query: { limit: PAGE_SIZE, cursor: pageParam } },
        }),
      ),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 0,
  })
  return { ...query, items: query.data?.pages.flatMap((page) => page.items) ?? [] }
}

/** Перечитує case з усіх місць, де його показано: сторінка перевірки й бічна панель процедури. */
function reloadCase(queryClient: QueryClient, caseId: string) {
  return Promise.all([
    queryClient.invalidateQueries({ queryKey: caseKeys.detail(caseId) }),
    queryClient.invalidateQueries({ queryKey: ['cases', 'tender'] }),
    queryClient.invalidateQueries({ queryKey: ['cases', 'list'] }),
  ])
}

function refreshCase(queryClient: QueryClient, item: Case) {
  queryClient.setQueryData(caseKeys.detail(item.id), item)
  queryClient.setQueryData(caseKeys.forTender(item.tender_id, item.dataset_id), item)
  void queryClient.invalidateQueries({ queryKey: ['cases', 'list'] })
}

/** Початок перевірки; повтор кліка й мережевий повтор несуть той самий ключ, тож запису не дублюється. */
export function useCreateCase(tenderId: string, datasetId: string) {
  const queryClient = useQueryClient()
  const attempt = useRef(new AttemptKey())
  return useMutation({
    mutationFn: async () => {
      const key = attempt.current.keyFor({ tenderId, datasetId })
      return unwrap(
        await api.POST('/api/v1/cases', {
          params: { header: { 'idempotency-key': key } },
          body: { tender_id: tenderId, dataset_id: datasetId },
        }),
      )
    },
    // Запис належить сесії, у якій розпочато: пізня відповідь після виходу/входу іншого не пише в кеш.
    onMutate: () => captureSession(queryClient),
    onSuccess: (created, _variables, session) => {
      attempt.current.reset()
      if (isSameSession(queryClient, session)) refreshCase(queryClient, created)
    },
    onError: (error, _variables, session) => {
      if (!isSameSession(queryClient, session)) return
      // Перевірка вже існує (інша вкладка або інший ключ): підтягуємо її замість повторного створення.
      if (error instanceof ApiFailure && error.code === 'case_exists') {
        void queryClient.invalidateQueries({ queryKey: caseKeys.forTender(tenderId, datasetId) })
      }
    },
  })
}

/** Змінені поля з базовою версією case; submitted: знімок чернетки для безпечного видалення після успіху. */
type UpdateVariables = { changes: CaseChanges; submitted: unknown }
type ReviewVariables = { input: ReviewInput; submitted: unknown }

export function useUpdateCase(caseId: string, draftKeyToClear: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async ({ changes }: UpdateVariables) =>
      unwrap(
        await api.PATCH('/api/v1/cases/{id}', {
          params: { path: { id: caseId } },
          body: {
            expected_revision: changes.expectedRevision,
            ...(changes.status !== undefined ? { status: changes.status } : {}),
            ...(changes.note !== undefined ? { note: changes.note } : {}),
          },
        }),
      ),
    onMutate: () => captureSession(queryClient),
    onSuccess: (updated, { submitted }, session) => {
      // Чернетка зникає лише після відповіді сервера й лише якщо її не змінили за цей час.
      discardDraftIf(draftKeyToClear, submitted)
      if (isSameSession(queryClient, session)) refreshCase(queryClient, updated)
    },
    onError: (error, _variables, session) => {
      if (isRevisionConflict(error) && isSameSession(queryClient, session)) void reloadCase(queryClient, caseId)
    },
  })
}

export function useDeleteCase(item: Case) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async () => {
      const result = await api.DELETE('/api/v1/cases/{id}', {
        params: { path: { id: item.id }, header: { 'if-match': `"${item.revision}"` } },
      })
      if (!result.response.ok) throw toApiFailure(result.response, result.error)
    },
    onMutate: () => captureSession(queryClient),
    onSuccess: async (_data, _variables, session) => {
      if (!isSameSession(queryClient, session) || !session?.owner) return
      for (const kind of ['note', 'review'] as const) {
        const key = draftKey(session.owner, kind, item.id)
        discardDraft(key)
        forgetAttempt(key)
      }
      await queryClient.cancelQueries({ queryKey: caseKeys.all })
      if (!isSameSession(queryClient, session)) return
      queryClient.setQueryData(caseKeys.forTender(item.tender_id, item.dataset_id), null)
      queryClient.removeQueries({ queryKey: caseKeys.detail(item.id) })
      queryClient.removeQueries({ queryKey: caseKeys.reviews(item.id) })
      await queryClient.invalidateQueries({ queryKey: ['cases', 'list'] })
    },
    onError: (error, _variables, session) => {
      if (isRevisionConflict(error) && isSameSession(queryClient, session)) void reloadCase(queryClient, item.id)
    },
  })
}

/**
 * Новий висновок. Ключ ідемпотентності живе разом із чернеткою й прив'язаний до змісту разом
 * із базовою ревізією: повтор після втраченої відповіді replay-иться, а змінений зміст отримує новий ключ.
 */
export function useCreateReview(caseId: string, draftKeyToClear: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async ({ input }: ReviewVariables) => {
      const key = attemptFor(draftKeyToClear).keyFor(input)
      return unwrap(
        await api.POST('/api/v1/cases/{id}/reviews', {
          params: { path: { id: caseId }, header: { 'idempotency-key': key } },
          body: input,
        }),
      )
    },
    onMutate: () => captureSession(queryClient),
    onSuccess: async (_created, { submitted }, session) => {
      forgetAttempt(draftKeyToClear)
      discardDraftIf(draftKeyToClear, submitted)
      if (!isSameSession(queryClient, session)) return
      // Кожен висновок збільшує ревізію case; поки вона не перечитана, наступний запис дав би хибний конфлікт.
      await Promise.all([
        reloadCase(queryClient, caseId),
        queryClient.invalidateQueries({ queryKey: caseKeys.reviews(caseId) }),
      ])
    },
    onError: (error, _variables, session) => {
      if (isRevisionConflict(error) && isSameSession(queryClient, session)) {
        void reloadCase(queryClient, caseId)
        void queryClient.invalidateQueries({ queryKey: caseKeys.reviews(caseId) })
      }
    },
  })
}
