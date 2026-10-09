import { ErrorState, LoadingState } from '@/components/states'
import { TableDisclosure } from '@/components/table-disclosure'
import { useQueryClient } from '@tanstack/react-query'
import { Button } from '@/components/ui/button'
import type { components } from '@/lib/api/schema'
import { ApiFailure } from '@/lib/api/errors'
import { formatPercent } from '@/features/tenders/format'
import { formatCount, formatDate, formatMoney } from '@/lib/format'
import { MonthlyChart, ConcentrationChart } from './buyer-charts'
import { concentrationChartRows, monthlyChartRows } from './chart-data'
import { concentrationReason, CONCENTRATION_STATE_LABELS, EXCLUSION_LABELS, MONTHLY_STATE_LABELS } from './labels'
import { useBuyerActivity, useBuyerConcentration, type ProfileFilters } from './use-buyers'

type BuyerActivity = components['schemas']['BuyerActivity']
type ConcentrationPoint = components['schemas']['ConcentrationPoint']

const MONTH_REASON_LABELS: Record<string, string> = {
  not_published: 'Не опубліковано у знімку',
}

const monthFormat = new Intl.DateTimeFormat('uk-UA', {
  month: 'long',
  year: 'numeric',
  timeZone: 'UTC',
})

/** HHI і частка: ненульове значення не округлюється до нуля. */
function formatRatio(value: number): string {
  if (value > 0 && value < 0.001) return 'менше 0,001'
  return value.toLocaleString('uk-UA', { maximumFractionDigits: 3 })
}

/** Огляд: дві незалежні секції; помилка однієї не ховає іншу. Період передається в обидві. */
export function BuyerOverview({
  buyerId,
  datasetId,
  filters,
}: {
  buyerId: string
  datasetId: string
  filters: ProfileFilters
}) {
  return (
    <div className="space-y-8">
      <ActivitySection buyerId={buyerId} datasetId={datasetId} filters={filters} />
      <ConcentrationSection buyerId={buyerId} datasetId={datasetId} filters={filters} />
    </div>
  )
}

function ActivitySection({
  buyerId,
  datasetId,
  filters,
}: {
  buyerId: string
  datasetId: string
  filters: ProfileFilters
}) {
  const activity = useBuyerActivity(buyerId, datasetId, filters)

  return (
    <section aria-labelledby="activity-title" className="space-y-3">
      <h2 id="activity-title" className="text-lg font-semibold">
        Активність по місяцях
      </h2>
      {activity.isPending && <LoadingState />}
      {activity.isError && <ChartError error={activity.error} onRetry={() => void activity.refetch()} />}
      {activity.isSuccess && <ActivityBody data={activity.data.data} />}
    </section>
  )
}

function ActivityBody({ data }: { data: BuyerActivity }) {
  const points = data.points
  return (
    <>
      <p className="text-sm text-muted-foreground">
        Період: {formatDate(data.date_from)} – {formatDate(data.date_to)}. Щоб місяці можна було порівнювати, враховано
        лише закупівлі з обов’язковим розкриттям; решту не враховано й перелічено нижче.
      </p>
      {data.exclusions.length > 0 && (
        <ul aria-label="Виключено з порівняння" className="space-y-1 text-sm">
          {data.exclusions.map((item) => (
            <li key={item.reason}>
              {EXCLUSION_LABELS[item.reason] ?? 'Інші закупівлі (не порівнюються)'}:{' '}
              <strong>{formatCount(item.count)}</strong>
            </li>
          ))}
        </ul>
      )}
      {points.length === 0 ? (
        <p className="text-sm text-muted-foreground">За обраний період немає місяців для показу.</p>
      ) : (
        <>
          <MonthlyChart rows={monthlyChartRows(points)} />
          <TableDisclosure label="активність по місяцях">
            <div role="region" tabIndex={0} aria-label="Активність по місяцях, UAH" className="overflow-x-auto">
              <table aria-label="Активність по місяцях, UAH" className="data-table w-full text-sm">
                <thead>
                  <tr className="text-left text-muted-foreground">
                    <th scope="col" className="py-2 pr-4">
                      Місяць
                    </th>
                    <th scope="col" className="py-2 pr-4">
                      Стан
                    </th>
                    <th scope="col" className="py-2 pr-4">
                      Процедур
                    </th>
                    <th scope="col" className="py-2 pr-4">
                      Сума
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {points.map((point) => {
                    const observed = point.state === 'observed'
                    const reason = point.reason ? (MONTH_REASON_LABELS[point.reason] ?? point.reason) : undefined
                    return (
                      <tr key={point.month} className="border-t">
                        <th scope="row" className="py-2 pr-4 text-left font-normal">
                          {monthFormat.format(new Date(point.month))}
                        </th>
                        <td className="py-2 pr-4">
                          {MONTHLY_STATE_LABELS[point.state]}
                          {reason && <span className="block text-xs text-muted-foreground">{reason}</span>}
                        </td>
                        <td className="py-2 pr-4">{observed ? formatCount(point.count) : 'Немає даних'}</td>
                        <td className="py-2 pr-4">{observed ? formatMoney(point.amount) : 'Немає даних'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </TableDisclosure>
        </>
      )}
    </>
  )
}

function ConcentrationSection({
  buyerId,
  datasetId,
  filters,
}: {
  buyerId: string
  datasetId: string
  filters: ProfileFilters
}) {
  const concentration = useBuyerConcentration(buyerId, datasetId, filters)

  return (
    <section aria-labelledby="concentration-title" className="space-y-3">
      <h2 id="concentration-title" className="text-lg font-semibold">
        Концентрація постачальників
      </h2>
      <p className="text-sm text-muted-foreground">
        Наскільки гроші замовника зосереджені в небагатьох постачальників. Для кожного місяця враховано суми договорів
        за попередні 365 днів. Індекс концентрації (HHI) змінюється від 0 до 1: чим ближче до 1, тим більша частка
        дістається одному постачальнику. Постачальником договору вважається основний переможець, тож це наближення.
      </p>
      {concentration.isPending && <LoadingState />}
      {concentration.isError && <ChartError error={concentration.error} onRetry={() => void concentration.refetch()} />}
      {concentration.isSuccess && <ConcentrationBody points={concentration.data.data.points} />}
    </section>
  )
}

/** Період графіка обмежений місячними проєкціями; новий dataset перечитується з профілю. */
function ChartError({ error, onRetry }: { error: Error; onRetry: () => void }) {
  const queryClient = useQueryClient()
  if (error instanceof ApiFailure && error.status === 422) {
    return (
      <p role="alert" className="text-sm text-attention">
        Для місячних графіків оберіть повні місяці або скиньте період. Концентрація доступна за датами на початку
        місяця; надто довгий період потрібно скоротити.
      </p>
    )
  }
  if (error instanceof ApiFailure && error.code === 'dataset_changed') {
    return (
      <div role="alert" className="space-y-3">
        <p className="text-sm text-attention">Дані оновилися. Перечитайте профіль замовника.</p>
        <Button
          variant="outline"
          onClick={() => void queryClient.invalidateQueries({ queryKey: ['buyers', 'detail'] })}
        >
          Оновити профіль
        </Button>
      </div>
    )
  }
  return <ErrorState onRetry={onRetry} correlationId={error instanceof ApiFailure ? error.correlationId : null} />
}

function ConcentrationBody({ points }: { points: ConcentrationPoint[] }) {
  return (
    <>
      <ConcentrationChart rows={concentrationChartRows(points)} />
      <TableDisclosure label="концентрація постачальників">
        <div role="region" tabIndex={0} aria-label="Концентрація постачальників, UAH" className="overflow-x-auto">
          <table aria-label="Концентрація постачальників, UAH" className="data-table w-full text-sm">
            <thead>
              <tr className="text-left text-muted-foreground">
                <th scope="col" className="py-2 pr-4">
                  Дата на початку місяця
                </th>
                <th scope="col" className="py-2 pr-4">
                  Стан
                </th>
                <th scope="col" className="py-2 pr-4">
                  Договорів у вікні
                </th>
                <th scope="col" className="py-2 pr-4">
                  Охоплено даними
                </th>
                <th scope="col" className="py-2 pr-4">
                  Індекс концентрації (HHI)
                </th>
                <th scope="col" className="py-2 pr-4">
                  Частка найбільшого постачальника
                </th>
              </tr>
            </thead>
            <tbody>
              {points.map((point) => {
                const observed = point.state === 'observed'
                const reason = point.state === 'observed' ? undefined : concentrationReason(point)
                return (
                  <tr key={point.as_of} className="border-t">
                    <th scope="row" className="py-2 pr-4 text-left font-normal">
                      {formatDate(point.as_of)}
                    </th>
                    <td className="py-2 pr-4">
                      {CONCENTRATION_STATE_LABELS[point.state]}
                      {reason && <span className="block text-xs text-muted-foreground">{reason}</span>}
                    </td>
                    <td className="py-2 pr-4">{formatCount(point.support)}</td>
                    <td className="py-2 pr-4">
                      {formatCount(point.coverage.observed)} з {formatCount(point.coverage.eligible)}
                    </td>
                    <td className="py-2 pr-4">
                      {observed && point.hhi !== null ? formatRatio(point.hhi) : 'Немає даних'}
                    </td>
                    <td className="py-2 pr-4">
                      {observed && point.top_supplier_share !== null
                        ? formatPercent(point.top_supplier_share)
                        : 'Немає даних'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </TableDisclosure>
    </>
  )
}
