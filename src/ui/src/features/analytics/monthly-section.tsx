import { DISCLOSURE_LABELS } from '@/features/tenders/labels'
import { MONTHLY_STATE_LABELS } from '@/features/buyers/labels'
import { formatCount } from '@/lib/format'
import type { components } from '@/lib/api/schema'
import { MonthlyBars } from './analytics-charts'
import { monthRange, monthlyChartRows, monthlyTableRows, partitionsFor } from './chart-data'
import { AmountCell, LoadStatus } from './load-status'
import { useStatsPages, type StatsComparison } from './use-stats'

type Period = components['schemas']['Period']

const monthFormat = new Intl.DateTimeFormat('uk-UA', { month: 'long', year: 'numeric', timeZone: 'UTC' })

const CELL_LABELS: Record<string, string> = {
  observed: MONTHLY_STATE_LABELS.observed ?? 'Спостережено',
  censored: MONTHLY_STATE_LABELS.censored ?? 'Неповні дані',
  unobserved: MONTHLY_STATE_LABELS.unobserved ?? 'Немає даних',
  missing: 'Немає запису',
  pending: 'Ще не завантажено',
}

/** Місячна активність: графік і таблиця з однієї сукупності; пропуски й цензуровані місяці лишаються null. */
export function MonthlySection({
  datasetId,
  comparison,
  period,
}: {
  datasetId: string
  comparison: StatsComparison
  period: Period
}) {
  const monthly = useStatsPages('monthly', datasetId, comparison)
  const months = monthRange(period.from, period.to)
  const partitions = partitionsFor(monthly.points, comparison)
  const rows = monthlyTableRows(monthly.points, months, partitions, monthly.complete)

  return (
    <section aria-labelledby="monthly-title" className="space-y-4">
      <h2 id="monthly-title" className="text-lg font-semibold">
        Процедури по місяцях
      </h2>
      <p className="text-sm text-muted-foreground">
        Кількість завершених процедур у гривнях за датою процедури (Європа/Київ).{' '}
        {comparison === 'comparable'
          ? 'Лише обов’язкове розкриття: порівнянна сукупність.'
          : 'Усі режими розкриття окремими стовпчиками; вони не складаються в один підсумок.'}{' '}
        Місяць без запису або з неповними даними не має стовпчика, і це не нуль. Суми показано як очікувану вартість за
        даними публікації, а не як суми договорів.
      </p>
      <LoadStatus stats={monthly} noun="місяці" />
      {months.length > 0 && monthly.points.length > 0 && (
        <>
          <MonthlyBars rows={monthlyChartRows(rows, months, partitions)} partitions={partitions} />
          <div role="region" tabIndex={0} aria-label="Процедури по місяцях, таблиця" className="overflow-x-auto">
            <table aria-label="Процедури по місяцях" className="data-table w-full text-sm">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th scope="col" className="py-2 pr-4">
                    Місяць
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Розкриття
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Стан
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Процедур
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Очікувана вартість
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={`${row.month}|${row.disclosure}`} className="border-t">
                    <th scope="row" className="py-2 pr-4 text-left font-normal">
                      {monthFormat.format(new Date(`${row.month}-01T00:00:00Z`))}
                    </th>
                    <td className="py-2 pr-4">
                      {DISCLOSURE_LABELS[row.disclosure as keyof typeof DISCLOSURE_LABELS] ?? row.disclosure}
                    </td>
                    <td className="py-2 pr-4">
                      {CELL_LABELS[row.state]}
                      {row.reason && <span className="block text-xs text-muted-foreground">{row.reason}</span>}
                    </td>
                    <td className="py-2 pr-4">{row.state === 'observed' ? formatCount(row.count) : 'Немає даних'}</td>
                    <td className="py-2 pr-4">
                      {row.state === 'observed' ? (
                        <AmountCell amount={row.amount} coverage={row.coverage} />
                      ) : (
                        'Немає даних'
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {monthly.query.isSuccess && monthly.points.length === 0 && (
        <p className="text-sm text-muted-foreground">За цих умов немає місячних записів.</p>
      )}
    </section>
  )
}
