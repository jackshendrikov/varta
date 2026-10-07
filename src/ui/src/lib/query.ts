import { MutationCache, QueryCache, QueryClient } from '@tanstack/react-query'
import { ApiFailure } from './api/errors'
import { resetCsrfToken } from './api/csrf'
import { sessionEpoch, startNewSession } from './session-epoch'
import { currentUserQuery } from '@/features/auth/session'

/** Клієнт запитів; відповідь 401 на будь-який запит завершує сесію в інтерфейсі, а не лишає тупик. */
export function createQueryClient(): QueryClient {
  const privateQueries = {
    predicate: (query: { queryKey: readonly unknown[] }) =>
      query.queryKey.length !== currentUserQuery.queryKey.length || query.queryKey[0] !== currentUserQuery.queryKey[0],
  }
  function clearPrivateData(cancelSession = false) {
    startNewSession()
    void client.cancelQueries(cancelSession ? undefined : privateQueries)
    client.removeQueries(privateQueries)
    client.getMutationCache().clear()
    resetCsrfToken()
    client.setQueryData(currentUserQuery.queryKey, null)
  }
  function expireSession(error: unknown) {
    if (error instanceof ApiFailure && error.status === 401 && (error.epoch ?? sessionEpoch()) === sessionEpoch()) {
      clearPrivateData(true)
    }
  }
  const client: QueryClient = new QueryClient({
    queryCache: new QueryCache({
      onError: expireSession,
      onSuccess: (data, query) => {
        if (!privateQueries.predicate(query) && data === null) clearPrivateData()
      },
    }),
    mutationCache: new MutationCache({ onError: expireSession }),
    defaultOptions: {
      queries: { staleTime: 60_000, retry: false, refetchOnWindowFocus: false },
      mutations: { retry: false },
    },
  })
  return client
}
