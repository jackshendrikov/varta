import { useInfiniteQuery } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import { filtersKey, toTenderQuery, type TenderFilters } from './filters'

export type TenderPage = components['schemas']['Page_TenderSummary_']

type PageParam = { cursor: string | null; datasetId: string | null }

/** Накопичена стрічка з курсором; dataset закріплюється з першої сторінки. */
export function useTenderFeed(filters: TenderFilters) {
  return useInfiniteQuery({
    queryKey: ['tenders', 'feed', filtersKey(filters)],
    initialPageParam: { cursor: null, datasetId: null } as PageParam,
    queryFn: async ({ pageParam }): Promise<TenderPage> =>
      unwrap(
        await api.GET('/api/v1/tenders', {
          params: { query: toTenderQuery(filters, pageParam) },
        }),
      ),
    getNextPageParam: (page): PageParam | undefined =>
      page.next_cursor
        ? { cursor: page.next_cursor, datasetId: page.dataset_id }
        : undefined,
  })
}
