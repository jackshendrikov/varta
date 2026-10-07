import { Link } from 'react-router'
import { ReviewPanel } from '@/components/review-panel'
import { ErrorState, LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { ApiFailure } from '@/lib/api/errors'
import { CaseControls } from './case-controls'
import { CASE_STATUS_LABELS } from './labels'
import { useCaseForTender, useCreateCase, type Case } from './use-cases'

/** Вміст перевірки: знімок, робочий стан і висновки. Спільний для картки процедури та сторінки case. */
export function CaseView({ caseItem, refreshing }: { caseItem: Case; refreshing: boolean }) {
  return (
    <div className="space-y-6">
      <p className="text-xs leading-6 text-muted-foreground">
        Знімок процедури зафіксовано під час початку перевірки, у публікації {caseItem.dataset_id}. Живі дані можуть
        відрізнятися.
      </p>
      <CaseControls key={`controls-${caseItem.id}`} caseItem={caseItem} caseRefreshing={refreshing} />
      <ReviewPanel key={`review-${caseItem.id}`} caseItem={caseItem} caseRefreshing={refreshing} />
    </div>
  )
}

/** Бічна панель картки процедури: знаходить власну перевірку або пропонує її почати. */
export function TenderWorkspace({ tenderId, datasetId }: { tenderId: string; datasetId: string }) {
  const found = useCaseForTender(tenderId, datasetId)
  const create = useCreateCase(tenderId, datasetId)

  if (found.isPending) return <LoadingState />
  if (found.isError) {
    return (
      <ErrorState
        correlationId={found.error instanceof ApiFailure ? found.error.correlationId : null}
        onRetry={() => void found.refetch()}
      />
    )
  }
  if (found.data === null) {
    return <StartCase busy={create.isPending} error={create.error} onStart={() => create.mutate()} />
  }
  return <CaseView caseItem={found.data} refreshing={found.isFetching} />
}

/** Стислий вхід для вузького екрана: повна форма відкривається окремою сторінкою. */
export function TenderWorkspaceEntry({ tenderId, datasetId }: { tenderId: string; datasetId: string }) {
  const found = useCaseForTender(tenderId, datasetId)
  const create = useCreateCase(tenderId, datasetId)

  if (found.isPending) return <LoadingState />
  if (found.isError) {
    return (
      <ErrorState
        correlationId={found.error instanceof ApiFailure ? found.error.correlationId : null}
        onRetry={() => void found.refetch()}
      />
    )
  }
  if (found.data === null) {
    return <StartCase busy={create.isPending} error={create.error} onStart={() => create.mutate()} />
  }
  return (
    <div className="space-y-3">
      <p className="text-sm">
        Статус: <strong>{CASE_STATUS_LABELS[found.data.status]}</strong>
      </p>
      <Button asChild>
        <Link to={`/cases/${found.data.id}`}>Відкрити перевірку</Link>
      </Button>
    </div>
  )
}

function StartCase({ busy, error, onStart }: { busy: boolean; error: Error | null; onStart: () => void }) {
  return (
    <div className="space-y-3">
      <p className="text-sm leading-7 text-muted-foreground">
        Перевірку ще не розпочато. Вона збереже знімок цієї процедури, щоб ваші висновки не змінювалися разом із
        оновленнями даних.
      </p>
      {error && (
        <p role="alert" className="text-sm text-attention">
          Не вдалося розпочати перевірку. Спробуйте ще раз.
        </p>
      )}
      <Button disabled={busy} onClick={onStart}>
        {busy ? 'Створюємо…' : 'Почати перевірку'}
      </Button>
    </div>
  )
}
