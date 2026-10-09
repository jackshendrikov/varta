import { CoverageNotice } from '@/components/meta'
import { LoadingState } from '@/components/states'
import { Card } from '@/components/ui/card'
import { formatPercent } from '@/features/tenders/format'
import { DISCLOSURE_LABELS } from '@/features/tenders/labels'
import { formatCount, formatMoney, formatCompactMoney } from '@/lib/format'
import { describeExclusion } from './chart-data'
import { StatsError } from './stats-error'
import { useOverview, type StatsComparison } from './use-stats'

/** Ключові числа вибраної сукупності; кожне має власний знаменник або одиницю. */
export function OverviewSection({ datasetId, comparison }: { datasetId: string; comparison: StatsComparison }) {
  const overview = useOverview(datasetId, comparison)

  return (
    <section aria-labelledby="overview-title" className="space-y-4">
      <h2 id="overview-title" className="text-lg font-semibold">
        Ключові числа
      </h2>
      {overview.isPending && <LoadingState />}
      {overview.isError && <StatsError error={overview.error} onRetry={() => void overview.refetch()} />}
      {overview.isSuccess && <OverviewBody data={overview.data.data} referenceN={overview.data.meta.reference_n} />}
    </section>
  )
}

type Overview = NonNullable<ReturnType<typeof useOverview>['data']>['data']

function OverviewBody({ data, referenceN }: { data: Overview; referenceN: number }) {
  const topShare = data.n_scored > 0 ? data.n_top_1pct / data.n_scored : null
  const amount = data.amounts[0] ?? null
  return (
    <>
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Kpi
          label="Завершені процедури"
          value={formatCount(data.n_catalog)}
          hint="Кількість процедур у гривнях; це не платежі й не транзакції."
        />
        <Kpi
          label="Оцінені моделлю"
          value={formatCount(data.n_scored)}
          hint="Процедури з модельною оцінкою пріоритету."
        />
        <Kpi
          label="Верхній 1% серед схожих за сумою"
          value={formatCount(data.n_top_1pct)}
          hint={
            topShare === null
              ? 'Частка не визначена: немає оцінених процедур.'
              : `Верхній 1% визначається окремо в кожній групі схожих за сумою закупівель ` +
                `серед ${formatCount(referenceN)} оцінених процедур набору. ` +
                `Тут це ${formatPercent(topShare)} оцінених процедур обраної сукупності.`
          }
        />
        <Kpi
          label="Очікувана вартість, UAH"
          value={formatCompactMoney(amount)}
          hint={`Точно: ${formatMoney(amount)}. Сума очікуваної вартості як опубліковано. Відома для ${formatCount(
            data.money_coverage.observed,
          )} із ${formatCount(data.money_coverage.eligible)} процедур; решта не входить до суми й не є нулем.`}
        />
      </div>
      <CoverageNotice coverage={data.money_coverage} />
      {data.exclusions.length > 0 && (
        <div className="space-y-1 text-sm">
          <p className="font-semibold">Виключено з порівняння</p>
          <ul aria-label="Виключено з порівняння" className="space-y-1">
            {data.exclusions.map((item) => (
              <li key={item.reason}>
                {describeExclusion(item.reason, DISCLOSURE_LABELS)}: <strong>{formatCount(item.count)}</strong> процедур
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  )
}

function Kpi({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <Card className="space-y-2">
      <p className="text-sm text-muted-foreground">{label}</p>
      <p className="metric-value">{value}</p>
      <p className="text-xs leading-6 text-muted-foreground">{hint}</p>
    </Card>
  )
}
