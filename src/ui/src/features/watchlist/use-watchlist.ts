import { useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import { useCursorList } from '@/features/buyers/use-cursor-list'
import { watchlistQuery, type WatchlistFilters } from './filters'

/** Черга з підписаним курсором; фільтри входять у ключ, тож курсори різних відборів не змішуються. */
export function useWatchlist(filters: WatchlistFilters) {
  return useCursorList(['watchlist', 'list', filters], null, async ({ cursor, datasetId }) =>
    unwrap(
      await api.GET('/api/v1/watchlist', {
        params: { query: { ...watchlistQuery(filters), cursor, dataset_id: datasetId } },
      }),
    ),
  )
}

/** Кількості за рівнями й правилами для огляду; dataset закріплюється тим самим знімком, що й решта огляду. */
export function useWatchlistSummary(datasetId: string | null) {
  return useQuery({
    queryKey: ['watchlist', 'summary', datasetId],
    enabled: datasetId !== null,
    queryFn: async () =>
      unwrap(await api.GET('/api/v1/watchlist/summary', { params: { query: { dataset_id: datasetId } } })),
  })
}

/** 503 без опублікованої вітрини чи набору даних: це «ще не опубліковано», а не збій. */
export function isWatchlistUnpublished(error: unknown): boolean {
  return (
    error instanceof ApiFailure &&
    error.status === 503 &&
    (error.code === 'watchlist_unavailable' || error.code === 'dataset_unavailable')
  )
}
