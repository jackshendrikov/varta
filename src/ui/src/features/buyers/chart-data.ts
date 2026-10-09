import type { components } from '@/lib/api/schema'

type MonthlyPoint = components['schemas']['MonthlyPoint']
type ConcentrationPoint = components['schemas']['ConcentrationPoint']

export type MonthlyChartRow = { label: string; count: number | null }
export type ConcentrationChartRow = {
  label: string
  hhi: number | null
  topShare: number | null
}

const shortMonth = new Intl.DateTimeFormat('uk-UA', {
  month: 'short',
  year: '2-digit',
  timeZone: 'UTC',
})

/** Непостережений місяць отримує null: графік пропускає стовпчик, а не малює нуль. */
export function monthlyChartRows(points: MonthlyPoint[]): MonthlyChartRow[] {
  return points.map((point) => ({
    label: shortMonth.format(new Date(point.month)),
    count: point.state === 'observed' ? (point.count ?? null) : null,
  }))
}

/** Цензуровані й відсутні точки дають null: лінія розривається, а не з’єднується через пропуск. */
export function concentrationChartRows(points: ConcentrationPoint[]): ConcentrationChartRow[] {
  return points.map((point) => {
    const observed = point.state === 'observed'
    return {
      label: shortMonth.format(new Date(point.as_of)),
      hhi: observed ? point.hhi : null,
      topShare: observed ? point.top_supplier_share : null,
    }
  })
}
