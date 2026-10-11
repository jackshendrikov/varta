import { Link } from 'react-router'
import { ArrowRight } from 'lucide-react'
import { ErrorState, LoadingState } from '@/components/states'
import { ApiFailure } from '@/lib/api/errors'
import { formatCount } from '@/lib/format'
import { LevelBadge } from './indicator-badges'
import { LEVELS, plural } from './rules'
import { isWatchlistUnpublished, useWatchlistSummary } from './use-watchlist'

/** Картка огляду: скільки процедур поза моделлю має спрацьовані правила, за рівнями, і вхід до черги. */
export function WatchlistSummaryCard({ datasetId }: { datasetId: string | null }) {
  const summary = useWatchlistSummary(datasetId)
  const data = summary.data?.data

  return (
    <section aria-labelledby="watchlist-title" className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="border-b border-border px-5 py-4">
        <h2 id="watchlist-title" className="text-lg font-semibold">
          Черга за індикаторами
        </h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Процедури поза областю моделі, де спрацювали предметні правила. Правило не доводить порушення.
        </p>
      </div>
      {(summary.isPending || summary.isError) && (
        <div className="p-4">
          {summary.isPending ? (
            <LoadingState />
          ) : isWatchlistUnpublished(summary.error) ? (
            <p className="text-sm leading-6 text-muted-foreground">
              Дані ще не опубліковано: черга з’явиться після публікації предметних індикаторів.
            </p>
          ) : (
            <ErrorState
              onRetry={() => void summary.refetch()}
              correlationId={summary.error instanceof ApiFailure ? summary.error.correlationId : null}
            />
          )}
        </div>
      )}
      {data && (
        <>
          <dl aria-label="Процедури за рівнями" className="divide-y divide-border">
            {data.levels.map((item) => (
              <div key={item.level} className="flex items-start justify-between gap-4 px-5 py-3">
                <dt className="min-w-0 space-y-1">
                  <LevelBadge level={item.level} />
                  <span className="block text-xs leading-5 text-muted-foreground">
                    {LEVELS[item.level].meaning}
                    {item.level === 3 ? '; у типовий список не входить' : ''}
                  </span>
                </dt>
                <dd className="text-lg font-semibold tabular-nums">{formatCount(item.count)}</dd>
              </div>
            ))}
          </dl>
          <p className="border-t border-border px-5 py-3 text-xs leading-5 text-muted-foreground">
            Правила застосовано до {formatCount(data.coverage.candidates)}{' '}
            {plural(data.coverage.candidates, 'процедури', 'процедур', 'процедур')} поза моделлю.
          </p>
        </>
      )}
      <div className="border-t border-border px-5 py-1">
        <Link to="/watchlist" className="inline-flex min-h-11 items-center gap-1 text-sm font-semibold text-primary">
          Відкрити чергу <ArrowRight aria-hidden="true" className="size-4" />
        </Link>
      </div>
    </section>
  )
}
