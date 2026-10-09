import { useEffect, useRef } from 'react'
import { useSearchParams } from 'react-router'
import { ErrorState, LoadingState, StorageUnavailableState, UnpublishedState } from '@/components/states'
import { ApiFailure, isDatasetUnpublished, isStorageUnavailable } from '@/lib/api/errors'
import { cn } from '@/lib/utils'
import { CpvSection, DisclosureSection } from './breakdown-sections'
import { DatasetSection } from './dataset-section'
import { MonthlySection } from './monthly-section'
import { OverviewSection } from './overview-section'
import { RegionsSection } from './regions-section'
import { useAnalyticsDataset, type StatsComparison } from './use-stats'

/**
 * Макроаналітика одного знімка. Усі блоки читають той самий dataset; сукупність (порівнянна чи всі
 * режими розкриття) обирається в адресі й однакова для ключових чисел, місяців і CPV.
 */
export function AnalyticsPage() {
  const [params, setParams] = useSearchParams()
  const comparison: StatsComparison = params.get('mode') === 'all' ? 'all' : 'comparable'
  const dataset = useAnalyticsDataset()
  const headingRef = useRef<HTMLHeadingElement>(null)
  const shownDataset = useRef<string | null>(null)
  const currentId = dataset.data?.data.dataset_id ?? null

  // Після оновлення на новий знімок сторінка перемальовується; фокус не лишається в body.
  useEffect(() => {
    if (currentId === null) return
    if (shownDataset.current !== null && shownDataset.current !== currentId) headingRef.current?.focus()
    shownDataset.current = currentId
  }, [currentId])

  if (dataset.isPending) return <LoadingState />
  if (dataset.isError) {
    const correlationId = dataset.error instanceof ApiFailure ? dataset.error.correlationId : null
    if (isDatasetUnpublished(dataset.error)) return <UnpublishedState subject="Аналітика" />
    if (isStorageUnavailable(dataset.error)) {
      return <StorageUnavailableState correlationId={correlationId} onRetry={() => void dataset.refetch()} />
    }
    return <ErrorState correlationId={correlationId} onRetry={() => void dataset.refetch()} />
  }

  const meta = dataset.data.data
  const datasetId = meta.dataset_id

  function select(next: StatsComparison) {
    setParams((current) => {
      const copy = new URLSearchParams(current)
      if (next === 'all') copy.set('mode', 'all')
      else copy.delete('mode')
      return copy
    })
  }

  return (
    <div className="analytics-page space-y-7">
      <div>
        <p className="eyebrow">Аналітика</p>
        <h1 ref={headingRef} tabIndex={-1}>
          Огляд даних
        </h1>
        <p className="page-description">
          Кількість і суми завершених процедур у гривнях, їх розподіл за місяцями, розділами CPV і режимами розкриття.
          Кожен графік і таблиця показують ту саму обрану групу закупівель. Суми означають очікувану вартість процедур,
          а не фактичні платежі.
        </p>
      </div>

      <nav aria-label="Розділи аналітики" className="flex flex-wrap gap-2 text-sm">
        {[
          ['overview-title', 'Ключові числа'],
          ['monthly-title', 'Динаміка'],
          ['regions-title', 'Регіони'],
          ['cpv-title', 'Предмет закупівлі'],
          ['disclosure-title', 'Оприлюднення'],
          ['dataset-title', 'Про дані'],
        ].map(([id, label]) => (
          <a
            key={id}
            href={`#${id}`}
            className={cn(
              'rounded-lg border border-border bg-card px-4 py-2.5 font-medium',
              'hover:border-primary hover:text-primary',
            )}
          >
            {label}
          </a>
        ))}
      </nav>

      <section aria-label="Сукупність" className="space-y-3">
        <div
          role="group"
          aria-label="Сукупність для аналітики"
          className="inline-flex rounded-lg border border-border bg-card p-1"
        >
          <ModeButton active={comparison === 'comparable'} onClick={() => select('comparable')}>
            Порівнянна
          </ModeButton>
          <ModeButton active={comparison === 'all'} onClick={() => select('all')}>
            Усі режими розкриття
          </ModeButton>
        </div>
        <p className="text-sm text-muted-foreground">
          {comparison === 'comparable'
            ? 'Лише обов’язкове розкриття: сукупність, яку можна порівнювати за часом. ' +
              'Добровільне й відкладене розкриття виключено й перелічено нижче.'
            : 'Усі режими розкриття разом, включно з відкладеним і добровільним, де дані неповні. ' +
              'Для порівнянь за часом оберіть «Порівнянна».'}
        </p>
      </section>

      <OverviewSection datasetId={datasetId} comparison={comparison} />
      <RegionsSection datasetId={datasetId} comparison={comparison} />
      <MonthlySection datasetId={datasetId} comparison={comparison} period={meta.period} />
      <CpvSection datasetId={datasetId} comparison={comparison} />
      <DisclosureSection datasetId={datasetId} />
      <DatasetSection dataset={meta} />
    </div>
  )
}

function ModeButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: string }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        'min-h-11 rounded-md px-4 text-sm font-semibold',
        active ? 'bg-primary-soft text-primary' : 'text-muted-foreground hover:text-foreground',
      )}
    >
      {children}
    </button>
  )
}
