import { QueryCache, QueryClient } from '@tanstack/react-query'
import { ApiFailure } from './api/errors'
import { currentUserQuery } from '@/features/auth/session'

/** Клієнт запитів; відповідь 401 на будь-який запит завершує сесію в інтерфейсі, а не лишає тупик. */
export function createQueryClient(): QueryClient {
  const client: QueryClient = new QueryClient({
    queryCache: new QueryCache({
      onError: (error) => {
        if (error instanceof ApiFailure && error.status === 401) {
          client.setQueryData(currentUserQuery.queryKey, null)
        }
      },
    }),
    defaultOptions: {
      queries: { staleTime: 60_000, retry: false, refetchOnWindowFocus: false },
      mutations: { retry: false },
    },
  })
  return client
}
