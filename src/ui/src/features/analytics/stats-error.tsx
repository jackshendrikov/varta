import { ErrorState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { ApiFailure } from '@/lib/api/errors'
import { isDatasetChanged, useResetAnalytics } from './use-stats'

/** Помилка блоку аналітики; новий знімок перечитує всю сторінку, а не один блок. */
export function StatsError({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  const reset = useResetAnalytics()
  if (isDatasetChanged(error)) {
    return (
      <div role="alert" className="space-y-3">
        <p className="text-sm text-attention">
          Дані оновилися. Оновіть аналітику, щоб усі блоки показували один знімок.
        </p>
        <Button variant="outline" onClick={() => void reset()}>
          Оновити аналітику
        </Button>
      </div>
    )
  }
  if (error instanceof ApiFailure && error.status === 422) {
    return (
      <p role="alert" className="text-sm text-attention">
        Цю комбінацію параметрів аналітика не підтримує. Змініть сукупність і повторіть.
      </p>
    )
  }
  return <ErrorState onRetry={onRetry} correlationId={error instanceof ApiFailure ? error.correlationId : null} />
}
