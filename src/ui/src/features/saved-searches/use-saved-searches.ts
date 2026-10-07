import { useInfiniteQuery, useMutation, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { captureSession, isSameSession, type SessionStamp } from '@/features/auth/session-guard'
import { discardDraftIf } from '@/features/cases/draft-store'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import type { SavedFilters } from './saved-filters'

export type SavedSearch = components['schemas']['SavedSearch']

const PAGE_SIZE = 50
// Приватний ключ: кеш очищується при виході та після 401.
const KEY = ['saved-searches'] as const

export function useSavedSearches() {
  const query = useInfiniteQuery({
    queryKey: KEY,
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam }) =>
      unwrap(await api.GET('/api/v1/saved-searches', { params: { query: { limit: PAGE_SIZE, cursor: pageParam } } })),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 0,
  })
  return { ...query, items: query.data?.pages.flatMap((page) => page.items) ?? [] }
}

/** Інвалідація лише в тій сесії, де розпочато запис: пізня відповідь не чіпає кеш наступного користувача. */
function refreshIfSame(queryClient: QueryClient, session: SessionStamp | undefined) {
  if (isSameSession(queryClient, session)) void queryClient.invalidateQueries({ queryKey: KEY })
}

export function useCreateSavedSearch(draftKeyToClear: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async ({ input }: { input: { name: string; filters: SavedFilters }; submitted: unknown }) =>
      unwrap(await api.POST('/api/v1/saved-searches', { body: input })),
    onMutate: () => captureSession(queryClient),
    onSuccess: (_created, { submitted }, session) => {
      // Чернетка зникає лише після відповіді сервера й лише якщо її не змінили за цей час.
      discardDraftIf(draftKeyToClear, submitted)
      refreshIfSame(queryClient, session)
    },
  })
}

export function useRenameSavedSearch(draftKeyToClear: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async ({
      input,
    }: {
      input: { id: string; name: string; expectedRevision: number }
      submitted: unknown
    }) =>
      unwrap(
        await api.PATCH('/api/v1/saved-searches/{id}', {
          params: { path: { id: input.id } },
          body: { name: input.name, expected_revision: input.expectedRevision },
        }),
      ),
    onMutate: () => captureSession(queryClient),
    onSuccess: (_updated, { submitted }) => discardDraftIf(draftKeyToClear, submitted),
    onSettled: (_data, _error, _variables, session) => refreshIfSame(queryClient, session),
  })
}

export function useDeleteSavedSearch() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (input: { id: string; revision: number }) => {
      const result = await api.DELETE('/api/v1/saved-searches/{id}', {
        params: { path: { id: input.id }, header: { 'if-match': `"${input.revision}"` } },
      })
      if (result.error !== undefined) unwrap(result)
    },
    onMutate: () => captureSession(queryClient),
    onSettled: (_data, _error, _variables, session) => refreshIfSame(queryClient, session),
  })
}
