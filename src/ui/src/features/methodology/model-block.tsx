import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'
import { ErrorState, LoadingState, StorageUnavailableState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { currentUserQuery } from '@/features/auth/session'
import { useAnalyticsDataset, useAnalyticsModel } from '@/features/analytics/use-stats'
import { ApiFailure, isDatasetUnpublished, isStorageUnavailable } from '@/lib/api/errors'
import { formatCount, formatDate, formatDateTime } from '@/lib/format'

/**
 * Актуальні дані про модель і знімок. Методика публічна, а ці відомості потребують сесії, тож гість бачить
 * лише пояснення, де їх знайти.
 */
export function ModelBlock() {
  const me = useQuery(currentUserQuery)
  const signedIn = Boolean(me.data)
  const dataset = useAnalyticsDataset({ enabled: signedIn, fresh: true })
  const model = useAnalyticsModel(signedIn)

  // Модель і знімок із різних публікацій не показуються разом: відбиток артефакта має збігатися.
  const mismatch =
    dataset.isSuccess && model.isSuccess && dataset.data.data.model_artifact_sha256 !== model.data.data.artifact_sha256
  const unpublished = [dataset.error, model.error].some(isDatasetUnpublished)
  const storageDown = !unpublished && [dataset.error, model.error].some(isStorageUnavailable)

  if (me.isPending) return null
  if (!signedIn) {
    return (
      <Card className="space-y-2" aria-labelledby="live-model-title">
        <h2 id="live-model-title" className="text-xl font-semibold">
          Модель і набір даних
        </h2>
        <p className="text-sm leading-7 text-muted-foreground">
          Актуальна модель, її ідентифікатор, період навчання та версія набору даних показуються після входу.{' '}
          <Link to="/login?returnTo=%2Fmethodology" className="font-semibold text-primary">
            Увійти
          </Link>
        </p>
      </Card>
    )
  }

  return (
    <Card className="space-y-4" aria-labelledby="live-model-title">
      <h2 id="live-model-title" className="text-xl font-semibold">
        Модель і набір даних
      </h2>
      {(dataset.isPending || model.isPending) && <LoadingState />}
      {unpublished && (
        <p className="text-sm text-muted-foreground">
          Дані ще не опубліковано: відомості про модель і знімок з’являться після публікації.
        </p>
      )}
      {(dataset.isError || model.isError) && !unpublished && (
        <RetryState
          storageDown={storageDown}
          correlationId={failureId(dataset.error ?? model.error)}
          onRetry={() => {
            void dataset.refetch()
            void model.refetch()
          }}
        />
      )}
      {mismatch && (
        <div role="alert" className="flex flex-wrap items-center gap-3 text-sm text-attention">
          <p>Відомості про знімок і модель належать різним публікаціям, тому їх не показано. Оновіть сторінку.</p>
          <Button
            variant="outline"
            onClick={() => {
              void dataset.refetch()
              void model.refetch()
            }}
          >
            Оновити
          </Button>
        </div>
      )}
      {dataset.isSuccess && model.isSuccess && !mismatch && (
        <>
          <dl className="grid gap-x-8 gap-y-2 text-sm sm:grid-cols-[max-content_1fr]">
            <dt className="text-muted-foreground">Період навчання</dt>
            <dd>{describeTraining(model.data.data.training_period)}</dd>
            <dt className="text-muted-foreground">Усі оцінені процедури набору</dt>
            <dd>{formatCount(dataset.data.data.reference_n)} процедур</dd>
            {dataset.data.data.source_time.observed_at && (
              <>
                <dt className="text-muted-foreground">Дані отримано</dt>
                <dd>{formatDateTime(dataset.data.data.source_time.observed_at)}</dd>
              </>
            )}
            {dataset.data.data.source_time.as_of && (
              <>
                <dt className="text-muted-foreground">Джерела перевірено станом на</dt>
                <dd>{formatDateTime(dataset.data.data.source_time.as_of)}</dd>
              </>
            )}
            <dt className="text-muted-foreground">Набір підготовлено</dt>
            <dd>{formatDateTime(dataset.data.data.built_at)}</dd>
          </dl>
          <p className="text-xs leading-6 text-muted-foreground">
            Оцінені процедури: лише ті, що лежать в області застосування моделі; решта без модельного бала.
          </p>
          <div className="space-y-1 text-sm">
            <h3 className="font-semibold">Обмеження моделі</h3>
            <ul aria-label="Обмеження моделі" className="list-inside list-disc space-y-1 text-muted-foreground">
              {model.data.data.limitations.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
          <details className="text-sm">
            <summary className="min-h-11 py-3 font-semibold">Версії моделі й даних</summary>
            <dl className="grid gap-3 rounded-lg bg-muted p-4 text-sm">
              {' '}
              <dt className="text-muted-foreground">Модель</dt>
              <dd className="font-mono break-all">{model.data.data.model_id}</dd>
              <dt className="text-muted-foreground">Відбиток артефакта</dt>
              <dd className="font-mono break-all text-xs">{model.data.data.artifact_sha256}</dd>
              <dt className="text-muted-foreground">Версія даних</dt>
              <dd className="font-mono break-all text-xs">{dataset.data.data.dataset_id}</dd>
            </dl>
          </details>
          <details className="text-sm">
            <summary className="min-h-11 cursor-pointer py-3 font-semibold">
              Технічні назви ознак ({formatCount(model.data.data.feature_names.length)})
            </summary>
            <p className="pb-2 text-xs leading-6 text-muted-foreground">
              Внутрішні імена ознак моделі. Зрозумілі описи показано в поясненні бала на картці процедури.
            </p>
            <ul aria-label="Технічні назви ознак" className="columns-1 gap-6 font-mono text-xs sm:columns-2">
              {model.data.data.feature_names.map((name) => (
                <li key={name} className="break-all">
                  {name}
                </li>
              ))}
            </ul>
          </details>
        </>
      )}
    </Card>
  )
}

function RetryState({
  storageDown,
  correlationId,
  onRetry,
}: {
  storageDown: boolean
  correlationId: string | null
  onRetry: () => void
}) {
  return storageDown ? (
    <StorageUnavailableState correlationId={correlationId} onRetry={onRetry} />
  ) : (
    <ErrorState correlationId={correlationId} onRetry={onRetry} />
  )
}

function failureId(error: unknown): string | null {
  return error instanceof ApiFailure ? error.correlationId : null
}

function describeTraining(period: Record<string, string>): string {
  const from = period.from
  const to = period.to
  if (!from || !to) return 'Не вказано'
  return `${formatDate(from)} – ${formatDate(to)}`
}
