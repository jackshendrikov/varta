import { useInfiniteQuery, useQueryClient, type QueryKey } from '@tanstack/react-query'
import { ApiFailure } from '@/lib/api/errors'

type CursorPage = {
  items: unknown[]
  next_cursor: string | null
  dataset_id: string
}
type PageParam = { cursor: string | null; datasetId: string | null }

/**
 * Накопичений список з keyset-курсором. Dataset закріплюється з першої сторінки
 * (або з датасету профілю, якщо він відомий); 409 dataset_changed починає список знову.
 */
export function useCursorList<P extends CursorPage>(
  queryKey: QueryKey,
  datasetId: string | null,
  fetchPage: (param: PageParam) => Promise<P>,
) {
  const queryClient = useQueryClient()
  const query = useInfiniteQuery({
    queryKey: [...queryKey, datasetId],
    initialPageParam: { cursor: null, datasetId } as PageParam,
    queryFn: ({ pageParam }) => fetchPage(pageParam),
    getNextPageParam: (page): PageParam | undefined =>
      page.next_cursor ? { cursor: page.next_cursor, datasetId: page.dataset_id } : undefined,
  })
  return {
    ...query,
    items: (query.data?.pages.flatMap((page) => page.items) ?? []) as P['items'][number][],
    firstPage: query.data?.pages[0],
    datasetChanged: query.error instanceof ApiFailure && query.error.code === 'dataset_changed',
    restart: async () => {
      // Новий dataset спершу читається з профілю; повтор старого закріпленого ID знову давав би 409.
      if (datasetId !== null) {
        await queryClient.invalidateQueries({ queryKey: ['buyers', 'detail'] })
      }
      await queryClient.resetQueries({ queryKey: [...queryKey, datasetId], exact: true })
    },
  }
}
