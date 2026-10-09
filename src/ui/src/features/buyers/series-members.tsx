import { Link } from 'react-router'
import { EmptyState, LoadingState } from '@/components/states'
import { useDictionary } from '@/features/tenders/dictionary'
import { tenderSubline, tenderTitle } from '@/features/tenders/format'
import { tenderPageHref } from '@/features/tenders/links'
import { formatDate, formatMoney } from '@/lib/format'
import { ListError } from './list-error'
import { LoadMore } from '@/components/cursor-load-more'
import { useSeriesMembers } from './use-buyers'

/** Склад серії: кожна процедура веде до своєї картки, а не до стрічки. */
export function SeriesMembers({ seriesId, datasetId }: { seriesId: string; datasetId: string }) {
  const list = useSeriesMembers(seriesId, datasetId)
  const dictionary = useDictionary()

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
    <div className="space-y-3">
      {list.isError && (
        <ListError
          error={list.error}
          datasetChanged={list.datasetChanged}
          onRetry={() => void list.refetch()}
          onRestart={list.restart}
        />
      )}
      {list.items.length === 0 ? (
        <EmptyState description="Процедур у складі серії не знайдено." />
      ) : (
        <table aria-label="Закупівлі серії" className="data-table w-full text-sm">
          <thead>
            <tr className="text-left text-muted-foreground">
              <th scope="col" className="py-2 pr-4">
                Процедура
              </th>
              <th scope="col" className="py-2 pr-4">
                Дата
              </th>
              <th scope="col" className="py-2 pr-4">
                Сума
              </th>
            </tr>
          </thead>
          <tbody>
            {list.items.map((tender) => (
              <tr key={tender.id} className="border-t">
                <td className="py-2 pr-4">
                  <Link to={tenderPageHref(tender.id)} className="text-primary underline-offset-4 hover:underline">
                    {tenderTitle(tender)}
                  </Link>
                  <span className="block text-xs text-muted-foreground">
                    {tenderSubline(tender, dictionary).join(' · ')}
                  </span>
                </td>
                <td className="py-2 pr-4">{formatDate(tender.regime_date)}</td>
                <td className="py-2 pr-4">{formatMoney(tender.tender_value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <LoadMore
        visible={list.hasNextPage}
        count={list.items.length}
        busy={list.isFetchingNextPage}
        onClick={() => void list.fetchNextPage()}
      />
    </div>
  )
}
