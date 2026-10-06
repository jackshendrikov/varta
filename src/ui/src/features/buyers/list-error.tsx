import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { ErrorState } from '@/components/states'
import { ApiFailure } from '@/lib/api/errors'

/**
 * Помилка списку. Зміна набору даних лікується перезапуском, 422 — зміною запиту
 * (повтор того самого запиту не допоможе), решта — повтором.
 */
export function ListError({
  error,
  datasetChanged,
  onRetry,
  onRestart,
}: {
  error: unknown
  datasetChanged: boolean
  onRetry: () => void
  onRestart: () => void
}) {
  if (datasetChanged) {
    return (
      <Card role="alert" className="space-y-4">
        <p className="text-sm leading-7">
          Дані оновилися. Почніть список знову.
        </p>
        <Button variant="outline" onClick={onRestart}>
          Почати знову
        </Button>
      </Card>
    )
  }
  if (error instanceof ApiFailure && error.status === 422) {
    return (
      <Card role="alert" className="space-y-4">
        <p className="text-sm leading-7">Змініть запит і спробуйте знову.</p>
      </Card>
    )
  }
  return (
    <ErrorState
      onRetry={onRetry}
      correlationId={error instanceof ApiFailure ? error.correlationId : null}
    />
  )
}
