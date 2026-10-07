import type { QueryClient } from '@tanstack/react-query'
import { sessionEpoch } from '@/lib/session-epoch'
import { currentUserQuery } from './session'

export type SessionStamp = { epoch: number; owner: string | null }

/** Фіксує власника й покоління сесії на початку запису. */
export function captureSession(queryClient: QueryClient): SessionStamp {
  return { epoch: sessionEpoch(), owner: queryClient.getQueryData(currentUserQuery.queryKey)?.id ?? null }
}

/** Чи належить відповідь поточній сесії того самого користувача. */
export function isSameSession(queryClient: QueryClient, stamp: SessionStamp | undefined): boolean {
  if (!stamp || stamp.owner === null) return false
  const owner = queryClient.getQueryData(currentUserQuery.queryKey)?.id ?? null
  return stamp.epoch === sessionEpoch() && stamp.owner === owner
}
