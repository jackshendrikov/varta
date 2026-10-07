import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame } from '@/components/charts/chart-frame'
import { formatCount } from '@/lib/format'
import { disclosureName, type MonthlyChartRow } from './chart-data'

const MIN_TICK_GAP = 16
const RANKED_LEFT_MARGIN = 12
const RANKED_LABEL_WIDTH = 96

const SERIES_COLORS: Record<string, string> = {
  mandatory: 'var(--primary)',
  voluntary: 'var(--muted-foreground)',
  deferred: 'var(--attention)',
}

const formatValue = (value: unknown) => formatCount(typeof value === 'number' ? value : null)

/** Кількість процедур по місяцях; місяць без спостереження (null) не має стовпчика. */
export function MonthlyBars({ rows, partitions }: { rows: MonthlyChartRow[]; partitions: string[] }) {
  return (
    <ChartFrame
      label="Кількість завершених процедур по місяцях, у гривнях"
      chart={
        <BarChart data={rows} accessibilityLayer={false}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="label" interval="preserveStartEnd" minTickGap={MIN_TICK_GAP} />
          <YAxis allowDecimals={false} tickFormatter={formatValue} />
          <Tooltip formatter={formatValue} />
          {partitions.length > 1 && <Legend />}
          {partitions.map((disclosure) => (
            <Bar
              key={disclosure}
              dataKey={disclosure}
              name={disclosureName(disclosure)}
              fill={SERIES_COLORS[disclosure] ?? 'var(--muted-foreground)'}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      }
    />
  )
}

export type RankedRow = { label: string; count: number }

/** Горизонтальні стовпчики найбільших груп; повний перелік — у таблиці під графіком. */
export function RankedBars({ rows, label, unit }: { rows: RankedRow[]; label: string; unit: string }) {
  return (
    <ChartFrame
      label={label}
      chart={
        <BarChart data={rows} layout="vertical" margin={{ left: RANKED_LEFT_MARGIN }} accessibilityLayer={false}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis type="number" allowDecimals={false} tickFormatter={formatValue} />
          <YAxis type="category" dataKey="label" width={RANKED_LABEL_WIDTH} />
          <Tooltip formatter={formatValue} />
          <Bar dataKey="count" name={unit} fill="var(--primary)" isAnimationActive={false} />
        </BarChart>
      }
    />
  )
}
