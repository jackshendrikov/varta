import { useEffect } from 'react'
import { useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'

export type StatsComparison = 'comparable' | 'all'
export type StatsDimension = 'monthly' | 'cpv' | 'disclosure'
type Exclusion = components['schemas']['Exclusion']

// Усі запити аналітики йдуть під одним префіксом і одним dataset, тож перечитуються разом.
const ROOT = ['analytics'] as const
const CURRENCY = 'UAH'
const PAGE_SIZE = 100

/** Знімок, до якого прив'язані всі блоки сторінки; решта запитів чекає на нього. */
export function useAnalyticsDataset({ enabled = true, fresh = false }: { enabled?: boolean; fresh?: boolean } = {}) {
  return useQuery({
    queryKey: [...ROOT, 'dataset'],
    enabled,
    // Методика звіряє знімок із моделлю, тож не бере застарілий знімок із кешу аналітики.
    ...(fresh ? { staleTime: 0 } : {}),
    queryFn: async () => unwrap(await api.GET('/api/v1/meta/dataset')),
  })
}

export function useAnalyticsModel(enabled: boolean) {
  return useQuery({
    queryKey: [...ROOT, 'model'],
    enabled,
    queryFn: async () => unwrap(await api.GET('/api/v1/meta/model')),
  })
}

export function useOverview(datasetId: string | null, comparison: StatsComparison) {
  return useQuery({
    queryKey: [...ROOT, 'overview', datasetId, comparison],
    enabled: datasetId !== null,
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/stats/overview', {
          params: { query: { dataset_id: datasetId, currency: CURRENCY, comparison } },
        }),
      ),
  })
}

/**
 * Усі сторінки виміру: повний перелік потрібен для остаточного сортування й підсумків. Помилка однієї
 * сторінки зупиняє довантаження й лишає `complete=false`, щоб інтерфейс назвав перелік неповним.
 */
export function useStatsPages(dimension: StatsDimension, datasetId: string | null, comparison: StatsComparison) {
  const query = useInfiniteQuery({
    queryKey: [...ROOT, dimension, datasetId, comparison],
    enabled: datasetId !== null,
    initialPageParam: null as string | null,
    queryFn: async ({ pageParam }) => {
      const params = {
        params: {
          query: { dataset_id: datasetId, currency: CURRENCY, comparison, limit: PAGE_SIZE, cursor: pageParam },
        },
      }
      if (dimension === 'monthly') return unwrap(await api.GET('/api/v1/stats/monthly', params))
      if (dimension === 'cpv') return unwrap(await api.GET('/api/v1/stats/cpv', params))
      return unwrap(await api.GET('/api/v1/stats/disclosure', params))
    },
    getNextPageParam: (page) => (page.data.has_more ? (page.data.next_cursor ?? undefined) : undefined),
  })
  const { hasNextPage, isFetchingNextPage, isFetchNextPageError, fetchNextPage } = query
  useEffect(() => {
    if (hasNextPage && !isFetchingNextPage && !isFetchNextPageError) void fetchNextPage()
  }, [hasNextPage, isFetchingNextPage, isFetchNextPageError, fetchNextPage])

  const pages = query.data?.pages ?? []
  const exclusions: Exclusion[] = pages[0]?.data.exclusions ?? []
  return {
    query,
    points: pages.flatMap((page) => page.data.points),
    groups: pages.flatMap((page) => page.data.groups),
    exclusions,
    // Перелік повний, коли завантажено всі сторінки; невдале оновлення вже повного переліку його не ламає.
    complete: pages.length > 0 && !query.hasNextPage,
    // Довантаження обірвалося: перелік неповний, і про це треба сказати.
    failedMidway: pages.length > 0 && query.hasNextPage && query.isFetchNextPageError,
    // Показано повний, але не оновлений перелік.
    refreshFailed: pages.length > 0 && !query.hasNextPage && query.isRefetchError,
    datasetChanged: isDatasetChanged(query.error),
  }
}

export function isDatasetChanged(error: unknown): boolean {
  return error instanceof ApiFailure && error.code === 'dataset_changed'
}

/**
 * Новий знімок: блоки скидаються разом, щоб на сторінці не змішувалися публікації. Запити старого знімка
 * видаляються без повторного читання (воно дало б лише 409), перечитується тільки сам знімок.
 */
export function useResetAnalytics() {
  const queryClient = useQueryClient()
  return async () => {
    await queryClient.cancelQueries({ queryKey: ROOT })
    queryClient.removeQueries({ queryKey: ROOT, predicate: (query) => query.queryKey[1] !== 'dataset' })
    await queryClient.resetQueries({ queryKey: [...ROOT, 'dataset'] })
  }
}
