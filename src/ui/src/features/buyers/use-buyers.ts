import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import { useCursorList } from './use-cursor-list'

export type BuyerPopulation = 'scored' | 'catalog'
export type BuyerListFilters = { population: BuyerPopulation; q: string }
export type ProfileFilters = {
  dateFrom: string | null
  dateTo: string | null
  cpv: string | null
}
export type SeriesViewDays = 30 | 90 | 365

const SECTION_LIMIT = 50

/** Замовники з серверним сортуванням; пошук і сукупність змінюють ключ, тож старі курсори не змішуються. */
export function useBuyers(filters: BuyerListFilters) {
  return useCursorList(
    ['buyers', 'list', filters.population, filters.q],
    null,
    async ({ cursor, datasetId }) =>
      unwrap(
        await api.GET('/api/v1/buyers', {
          params: {
            query: {
              population: filters.population,
              q: filters.q || null,
              cursor,
              dataset_id: datasetId,
            },
          },
        }),
      ),
  )
}

/** Профіль за зрізом; без фільтрів сервер віддає весь опублікований каталог. */
export function useBuyerProfile(buyerId: string, filters: ProfileFilters) {
  return useQuery({
    queryKey: ['buyers', 'detail', buyerId, filters],
    // Старий профіль лишається на екрані, поки новий зріз вантажиться.
    placeholderData: keepPreviousData,
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/buyers/{id}', {
          params: {
            path: { id: buyerId },
            query: {
              date_from: filters.dateFrom,
              date_to: filters.dateTo,
              cpv: filters.cpv,
            },
          },
        }),
      ),
  })
}

/**
 * Місячна активність у UAH з тим самим періодом, що й профіль; dataset фіксує профіль,
 * щоб графіки не змішувалися з даними іншого знімка.
 */
export function useBuyerActivity(
  buyerId: string,
  datasetId: string,
  filters: ProfileFilters,
) {
  return useQuery({
    queryKey: ['buyers', 'activity', buyerId, datasetId, filters],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/buyers/{id}/activity', {
          params: {
            path: { id: buyerId },
            query: {
              dataset_id: datasetId,
              date_from: filters.dateFrom,
              date_to: filters.dateTo,
              currency: 'UAH',
              comparison: 'comparable',
            },
          },
        }),
      ),
  })
}

/** HHI і частка топ-постачальника; сервер приймає лише UAH, період за вікнами як у профілі. */
export function useBuyerConcentration(
  buyerId: string,
  datasetId: string,
  filters: ProfileFilters,
) {
  return useQuery({
    queryKey: ['buyers', 'concentration', buyerId, datasetId, filters],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/buyers/{id}/concentration', {
          params: {
            path: { id: buyerId },
            query: {
              dataset_id: datasetId,
              date_from: filters.dateFrom,
              date_to: filters.dateTo,
              currency: 'UAH',
            },
          },
        }),
      ),
  })
}

/** Постачальники замовника з агрегатом за процедурами; summary однаковий на кожній сторінці. */
export function useBuyerSuppliers(buyerId: string, datasetId: string) {
  return useCursorList(
    ['buyers', 'suppliers', buyerId],
    datasetId,
    async ({ cursor, datasetId: pinned }) =>
      unwrap(
        await api.GET('/api/v1/buyers/{id}/suppliers', {
          params: {
            path: { id: buyerId },
            query: {
              currency: 'UAH',
              limit: SECTION_LIMIT,
              cursor,
              dataset_id: pinned,
            },
          },
        }),
      ),
  )
}

/** Моніторинги замовника (історія); scope фіксує сервер. */
export function useBuyerMonitorings(buyerId: string, datasetId: string) {
  return useCursorList(
    ['buyers', 'monitorings', buyerId],
    datasetId,
    async ({ cursor, datasetId: pinned }) =>
      unwrap(
        await api.GET('/api/v1/buyers/{id}/monitorings', {
          params: {
            path: { id: buyerId },
            query: { limit: SECTION_LIMIT, cursor, dataset_id: pinned },
          },
        }),
      ),
  )
}

/** Серії замовника; view_days обмежує перегляд, cpv звужує, а визначення серії не змінює. */
export function useBuyerSeries(
  buyerId: string,
  datasetId: string,
  viewDays: SeriesViewDays,
  cpv: string | null,
) {
  return useCursorList(
    ['buyers', 'series', buyerId, viewDays, cpv],
    datasetId,
    async ({ cursor, datasetId: pinned }) =>
      unwrap(
        await api.GET('/api/v1/buyers/{id}/series', {
          params: {
            path: { id: buyerId },
            query: {
              currency: 'UAH',
              view_days: viewDays,
              cpv,
              limit: SECTION_LIMIT,
              cursor,
              dataset_id: pinned,
            },
          },
        }),
      ),
  )
}

/** Склад серії: картки процедур-членів. */
export function useSeriesMembers(seriesId: string, datasetId: string) {
  return useCursorList(
    ['series', 'members', seriesId],
    datasetId,
    async ({ cursor, datasetId: pinned }) =>
      unwrap(
        await api.GET('/api/v1/series/{id}/members', {
          params: {
            path: { id: seriesId },
            query: { limit: SECTION_LIMIT, cursor, dataset_id: pinned },
          },
        }),
      ),
  )
}
