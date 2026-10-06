import { queryOptions } from '@tanstack/react-query'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'

export type UserProfile = components['schemas']['UserProfile']

export const currentUserQuery = queryOptions({
  queryKey: ['me'],
  // Гостьова сесія — штатний стан, а не помилка: повертаємо null.
  queryFn: async (): Promise<UserProfile | null> => {
    try {
      return unwrap(await api.GET('/api/v1/me'))
    } catch (error) {
      if (error instanceof ApiFailure && error.status === 401) return null
      throw error
    }
  },
  staleTime: 5 * 60_000,
  retry: false,
})
