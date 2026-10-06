import { EmptyState, LoadingState } from '@/components/states'
import { formatPercent } from '@/features/tenders/format'
import { formatCount, formatMoney } from '@/lib/format'
import { ATTRIBUTION_LABELS } from './labels'
import { ListError } from './list-error'
import { LoadMore } from './load-more'
import { useBuyerSuppliers } from './use-buyers'

/** Постачальники замовника; без назви сервер показує хеш, тож він і є ідентифікатором. */
export function BuyerSuppliers({
  buyerId,
  datasetId,
}: {
  buyerId: string
  datasetId: string
}) {
  const list = useBuyerSuppliers(buyerId, datasetId)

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

  const summary = list.firstPage?.summary
  return (
    <section aria-labelledby="suppliers-title" className="space-y-4">
      <h2 id="suppliers-title" className="text-lg font-semibold">
        Постачальники
      </h2>
      {summary && (
        <section
          aria-label="Невизначена атрибуція"
          className="rounded-xl border p-4 text-sm"
        >
          <p>
            Процедур без визначеного постачальника:{' '}
            {formatCount(summary.unattributed_n_procedures)}. Сума:{' '}
            {formatMoney(summary.unattributed_amount)}.
          </p>
          <p className="mt-2 text-muted-foreground">
            Частка рахується від суми {formatMoney(summary.procedure_amount)} за{' '}
            {formatCount(summary.n_procedures)} процедур.
          </p>
        </section>
      )}

      {list.isError && (
        <ListError
          error={list.error}
          datasetChanged={list.datasetChanged}
          onRetry={() => void list.refetch()}
          onRestart={list.restart}
        />
      )}

      {list.items.length === 0 ? (
        <EmptyState description="Постачальників за процедурами замовника не знайдено." />
      ) : (
        <div
          role="region"
          tabIndex={0}
          aria-label="Постачальники замовника"
          className="overflow-x-auto"
        >
          <table
            aria-label="Постачальники замовника"
            className="w-full text-sm"
          >
            <thead>
              <tr className="text-left text-muted-foreground">
                <th scope="col" className="py-2 pr-4">
                  Постачальник
                </th>
                <th scope="col" className="py-2 pr-4">
                  Процедур
                </th>
                <th scope="col" className="py-2 pr-4">
                  Сума
                </th>
                <th scope="col" className="py-2 pr-4">
                  Частка
                </th>
                <th scope="col" className="py-2 pr-4">
                  Атрибуція
                </th>
              </tr>
            </thead>
            <tbody>
              {list.items.map((item) => (
                <tr key={item.id_hash} className="border-t">
                  <td className="py-2 pr-4">
                    {item.name ?? 'Назва не вказана'}
                    <span className="block font-mono text-xs text-muted-foreground">
                      {item.id_hash.slice(0, 8)}
                    </span>
                  </td>
                  <td className="py-2 pr-4">{formatCount(item.n_tenders)}</td>
                  <td className="py-2 pr-4">{formatMoney(item.amount)}</td>
                  <td className="py-2 pr-4">
                    {item.share === null
                      ? 'Немає даних'
                      : formatPercent(item.share)}
                  </td>
                  <td className="py-2 pr-4">
                    {ATTRIBUTION_LABELS[item.attribution]}
                    {item.coverage.status !== 'complete' && (
                      <span className="block text-xs text-muted-foreground">
                        Покриття: {formatCount(item.coverage.observed)} з{' '}
                        {formatCount(item.coverage.eligible)}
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
