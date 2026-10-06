import { useQuery } from '@tanstack/react-query'
import { Navigate, Outlet, useLocation } from 'react-router'
import { ErrorState, LoadingState } from '@/components/states'
import { ApiFailure } from '@/lib/api/errors'
import { currentUserQuery } from './session'

/** Пускає лише підтверджену сесію; без входу — на /login, без онбордингу — на /onboarding. */
export function RequireSession() {
  const location = useLocation()
  const me = useQuery(currentUserQuery)

  if (me.isPending) return <LoadingState />
  if (me.isError) {
    const correlationId =
      me.error instanceof ApiFailure ? me.error.correlationId : null
    return (
      <ErrorState
        onRetry={() => void me.refetch()}
        correlationId={correlationId}
      />
    )
  }
  if (me.data === null) {
    const returnTo = encodeURIComponent(
      `${location.pathname}${location.search}`,
    )
    return <Navigate to={`/login?returnTo=${returnTo}`} replace />
  }
  if (!me.data.onboarding_completed && location.pathname !== '/onboarding') {
    return <Navigate to="/onboarding" replace />
  }
  return <Outlet />
}
