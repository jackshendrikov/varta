import { LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import type { components } from '@/lib/api/schema'
import { formatCount, formatMoney } from '@/lib/format'
import { partialCoverage } from './chart-data'
import { StatsError } from './stats-error'
import type { useStatsPages } from './use-stats'

type Stats = ReturnType<typeof useStatsPages>
type Money = components['schemas']['Money']
type Coverage = components['schemas']['Coverage']

/**
 * Стан завантаження блоку, що читає всі сторінки: початкове читання, зміна знімка, обірване довантаження
 * чи невдале оновлення. Зміна знімка завжди веде до кнопки оновлення всієї аналітики, а не до повтору
 * зі старим курсором, який знову дав би 409.
 */
export function LoadStatus({ stats, noun }: { stats: Stats; noun: string }) {
  const { query } = stats
  const hasRows = stats.points.length + stats.groups.length > 0
  if (stats.datasetChanged) return <StatsError error={query.error} onRetry={() => void query.refetch()} />
  if (query.isPending) return <LoadingState />
  if (query.isError && !hasRows) return <StatsError error={query.error} onRetry={() => void query.refetch()} />
  if (stats.failedMidway) {
    return (
      <div role="alert" className="flex flex-wrap items-center gap-3 text-sm text-attention">
        <p>Завантажено не всі {noun}: показано лише частину, відсутнє не означає нуль.</p>
        <Button variant="outline" onClick={() => void query.fetchNextPage()}>
          Спробувати знову
        </Button>
      </div>
    )
  }
  if (stats.refreshFailed) {
    return (
      <div role="status" className="flex flex-wrap items-center gap-3 text-sm text-attention">
        <p>Не вдалося оновити дані: показано попередньо завантажений повний перелік.</p>
        <Button variant="outline" onClick={() => void query.refetch()}>
          Оновити
        </Button>
      </div>
    )
  }
  if (query.isSuccess && !stats.complete) {
    return (
      <p role="status" className="text-sm text-muted-foreground">
        Завантажуємо решту: {noun}…
      </p>
    )
  }
  return null
}

/** Сума з поміткою про покриття: занижену суму не видають за повну. */
export function AmountCell({ amount, coverage }: { amount: Money | null; coverage: Coverage | null }) {
  const partial = partialCoverage(coverage)
  return (
    <>
      <span className="whitespace-nowrap tabular-nums">{amount ? formatMoney(amount) : 'Немає даних'}</span>
      {partial && (
        <span className="block text-xs text-muted-foreground">
          відома для {formatCount(partial.observed)} із {formatCount(partial.eligible)} процедур
        </span>
      )}
    </>
  )
}
