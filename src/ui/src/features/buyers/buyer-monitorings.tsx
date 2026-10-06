import { Link } from 'react-router'
import { EmptyState, LoadingState } from '@/components/states'
import { MONITORING_STATUSES } from '@/features/tenders/labels'
import { tenderPageHref } from '@/features/tenders/links'
import { formatDate } from '@/lib/format'
import { TEMPORAL_LABELS } from './labels'
import { ListError } from './list-error'
import { LoadMore } from './load-more'
import { useBuyerMonitorings } from './use-buyers'

/**
 * Моніторинги замовника: кожен рядок веде до своєї процедури і має дату фокусу.
 * Статус не зводиться до одного badge, сирий статус джерела показується окремо.
 */
export function BuyerMonitorings({
  buyerId,
  datasetId,
}: {
  buyerId: string
  datasetId: string
}) {
  const list = useBuyerMonitorings(buyerId, datasetId)

  if (list.isPending) return <LoadingState />

  if (list.isError && list.items.length === 0) {
    return (
      <ListError
        error={list.error}
        datasetChanged={list.datasetChanged}
        onRetry={() => void list.refetch()}
        onRestart={list.restart}
      />
    )
  }

  return (
    <section aria-labelledby="monitorings-title" className="space-y-4">
      <h2 id="monitorings-title" className="text-lg font-semibold">
        Моніторинги
      </h2>
      {list.isError && (
        <ListError
          error={list.error}
          datasetChanged={list.datasetChanged}
          onRetry={() => void list.refetch()}
          onRestart={list.restart}
        />
      )}
      {list.items.length === 0 ? (
        <EmptyState description="Моніторингів за замовником не знайдено." />
      ) : (
        <div
          role="region"
          tabIndex={0}
          aria-label="Моніторинги замовника"
          className="overflow-x-auto"
        >
          <table aria-label="Моніторинги замовника" className="w-full text-sm">
            <thead>
              <tr className="text-left text-muted-foreground">
                <th scope="col" className="py-2 pr-4">
                  Процедура
                </th>
                <th scope="col" className="py-2 pr-4">
                  Дата фокусу
                </th>
                <th scope="col" className="py-2 pr-4">
                  Щодо дати процедури
                </th>
                <th scope="col" className="py-2 pr-4">
                  Статус
                </th>
              </tr>
            </thead>
            <tbody>
              {list.items.map((monitoring) => (
                <tr key={monitoring.id} className="border-t">
                  <td className="py-2 pr-4">
                    <Link
                      to={tenderPageHref(monitoring.tender_id)}
                      className="text-primary underline-offset-4 hover:underline"
                    >
                      Відкрити процедуру
                    </Link>
                  </td>
                  <td className="py-2 pr-4">
                    {formatDate(monitoring.focal_date)}
                  </td>
                  <td className="py-2 pr-4">
                    {TEMPORAL_LABELS[monitoring.temporal_relation]}
                  </td>
                  <td className="py-2 pr-4">
                    {MONITORING_STATUSES[monitoring.status]}
                    {monitoring.raw_status && (
                      <span className="block text-xs text-muted-foreground">
                        у джерелі: {monitoring.raw_status}
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <LoadMore
        visible={list.hasNextPage}
        count={list.items.length}
        busy={list.isFetchingNextPage}
        onClick={() => void list.fetchNextPage()}
      />
    </section>
  )
}
