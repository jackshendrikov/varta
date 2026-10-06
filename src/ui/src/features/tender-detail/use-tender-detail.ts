import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import type { components, paths } from '@/lib/api/schema'

const SECTION_LIMIT = 50

type MonitoringScope = NonNullable<
  NonNullable<paths['/api/v1/tenders/{id}/monitorings']['get']['parameters']['query']>['scope']
>
type RelatedRelation = NonNullable<
  NonNullable<paths['/api/v1/tenders/{id}/related']['get']['parameters']['query']>['relation']
>

type PagedSection<T> = {
  items: T[]
  has_more: boolean
  next_cursor: string | null
}

/** Стан секції, зведений з кількох запитів; одна сторінка віддає лише один scope чи relation. */
export type Section<T> = {
  items: T[]
  hasMore: boolean
  isFetchingNextPage: boolean
  fetchNextPage: () => void
  isPending: boolean
  isError: boolean
  error: Error | null
  refetch: () => void
}

/** Реквізити процедури; ключ спільний із шухлядкою, щоб переходи не дублювали запит. */
export function useTenderDetail(tenderId: string) {
  return useQuery({
    queryKey: ['tenders', 'detail', tenderId],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/tenders/{id}', {
          params: { path: { id: tenderId }, query: {} },
        }),
      ),
  })
}

/** Пояснення бала; запит має сенс лише для оціненої процедури. */
export function useTenderExplanation(tenderId: string, datasetId: string, enabled: boolean) {
  return useQuery({
    queryKey: ['tenders', 'explanation', tenderId, datasetId],
    enabled,
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/tenders/{id}/explanation', {
          params: { path: { id: tenderId }, query: { dataset_id: datasetId } },
        }),
      ),
  })
}

/** Моніторинги процедури та історія замовника: сервер віддає лише один scope за запит. */
export function useTenderMonitorings(
  tenderId: string,
  datasetId: string,
): Section<components['schemas']['Monitoring']> {
  const tender = useMonitoringScope(tenderId, datasetId, 'tender')
  const history = useMonitoringScope(tenderId, datasetId, 'buyer_history')
  return combine([tender, history])
}

/** Пов'язані процедури за обома типами зв'язку; сервер без параметра віддає лише series_member. */
export function useTenderRelated(tenderId: string, datasetId: string): Section<components['schemas']['RelatedTender']> {
  const series = useRelatedRelation(tenderId, datasetId, 'series_member')
  const pairs = useRelatedRelation(tenderId, datasetId, 'prior_pair')
  return combine([series, pairs])
}

function useMonitoringScope(tenderId: string, datasetId: string, scope: MonitoringScope) {
  return useInfiniteQuery({
    queryKey: ['tenders', 'monitorings', tenderId, datasetId, scope],
    initialPageParam: null as string | null,
    getNextPageParam: (page: PagedSection<components['schemas']['Monitoring']>) => page.next_cursor ?? undefined,
    queryFn: async ({ pageParam }): Promise<PagedSection<components['schemas']['Monitoring']>> =>
      unwrap(
        await api.GET('/api/v1/tenders/{id}/monitorings', {
          params: {
            path: { id: tenderId },
            query: { dataset_id: datasetId, limit: SECTION_LIMIT, scope, cursor: pageParam },
          },
        }),
      ),
  })
}

function useRelatedRelation(tenderId: string, datasetId: string, relation: RelatedRelation) {
  return useInfiniteQuery({
    queryKey: ['tenders', 'related', tenderId, datasetId, relation],
    initialPageParam: null as string | null,
    getNextPageParam: (page: PagedSection<components['schemas']['RelatedTender']>) => page.next_cursor ?? undefined,
    queryFn: async ({ pageParam }): Promise<PagedSection<components['schemas']['RelatedTender']>> =>
      unwrap(
        await api.GET('/api/v1/tenders/{id}/related', {
          params: {
            path: { id: tenderId },
            query: { dataset_id: datasetId, limit: SECTION_LIMIT, relation, cursor: pageParam },
          },
        }),
      ),
  })
}

type SourceQuery<T> = {
  data?: { pages: PagedSection<T>[] }
  hasNextPage: boolean
  isFetchingNextPage: boolean
  fetchNextPage: () => unknown
  isPending: boolean
  isError: boolean
  error: Error | null
  refetch: () => unknown
}

function combine<T>(queries: SourceQuery<T>[]): Section<T> {
  return {
    items: queries.flatMap((query) => query.data?.pages.flatMap((page) => page.items) ?? []),
    hasMore: queries.some((query) => query.hasNextPage && !query.isError && !query.isPending),
    isFetchingNextPage: queries.some((query) => query.isFetchingNextPage),
    fetchNextPage: () => {
      for (const query of queries) {
        if (query.hasNextPage && !query.isFetchingNextPage && !query.isError) void query.fetchNextPage()
      }
    },
    isPending: queries.some((query) => query.isPending),
    isError: queries.some((query) => query.isError),
    error: queries.find((query) => query.isError)?.error ?? null,
    refetch: () => {
      for (const query of queries) void query.refetch()
    },
  }
}
