import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame } from '@/components/charts/chart-frame'
import { formatCount } from '@/lib/format'
import { useMediaQuery } from '@/lib/use-media-query'
import { disclosureName, type MonthlyChartRow } from './chart-data'

const MIN_TICK_GAP = 16
const RANKED_LEFT_MARGIN = 12
// Ширина підписів росте з найдовшою назвою, але не більше межі; довші назви скорочуються, повна є в таблиці.
const RANKED_LABEL_MIN = 48
const RANKED_LABEL_MAX = 190
// На широкому екрані графік має запас ширини, тож назви розділів скорочуються менше.
const RANKED_LABEL_MAX_WIDE = 340
const LABEL_CHAR_PX = 6.6

const SERIES_COLORS: Record<string, string> = {
  mandatory: 'var(--primary)',
  voluntary: 'var(--muted-foreground)',
  deferred: 'var(--attention)',
}

const formatValue = (value: unknown) => formatCount(typeof value === 'number' ? value : null)
const compact = new Intl.NumberFormat('uk-UA', { notation: 'compact', maximumFractionDigits: 1 })
const formatAxis = (value: number) => compact.format(value)
const tooltipStyle = { border: '1px solid var(--border)', borderRadius: 12, fontSize: 12, padding: '12px 16px' }

/** Кількість процедур по місяцях; місяць без спостереження (null) не має стовпчика. */
export function MonthlyBars({ rows, partitions }: { rows: MonthlyChartRow[]; partitions: string[] }) {
  return (
    <ChartFrame
      label="Кількість завершених процедур по місяцях, у гривнях"
      chart={
        <BarChart data={rows} margin={{ top: 10, right: 8, left: -10, bottom: 8 }} accessibilityLayer>
          <CartesianGrid vertical={false} strokeDasharray="3 4" stroke="var(--border)" />
          <XAxis
            dataKey="label"
            interval="preserveStartEnd"
            minTickGap={MIN_TICK_GAP}
            tickLine={false}
            axisLine={false}
            tickMargin={12}
          />
          <YAxis allowDecimals={false} tickFormatter={formatAxis} tickLine={false} axisLine={false} />
          <Tooltip
            formatter={formatValue}
            contentStyle={tooltipStyle}
            cursor={{ fill: 'var(--primary-soft)', opacity: 0.6 }}
          />
          {partitions.length > 1 && <Legend />}
          {partitions.map((disclosure) => (
            <Bar
              key={disclosure}
              dataKey={disclosure}
              name={disclosureName(disclosure)}
              fill={SERIES_COLORS[disclosure] ?? 'var(--muted-foreground)'}
              isAnimationActive={false}
              radius={[4, 4, 0, 0]}
              maxBarSize={32}
            />
          ))}
        </BarChart>
      }
    />
  )
}

export type RankedRow = { label: string; count: number }

/** Горизонтальні стовпчики найбільших груп; повний перелік у таблиці під графіком. */
export function RankedBars({ rows, label, unit }: { rows: RankedRow[]; label: string; unit: string }) {
  const wide = useMediaQuery('(min-width: 1024px)')
  const labelMax = wide ? RANKED_LABEL_MAX_WIDE : RANKED_LABEL_MAX
  const longest = Math.max(0, ...rows.map((row) => row.label.length))
  const labelWidth = Math.min(labelMax, Math.max(RANKED_LABEL_MIN, Math.ceil(longest * LABEL_CHAR_PX) + 8))
  const maxChars = Math.floor((labelMax - 8) / LABEL_CHAR_PX)
  return (
    <ChartFrame
      label={label}
      height={Math.max(280, rows.length * 36 + 60)}
      chart={
        <BarChart
          data={rows}
          layout="vertical"
          margin={{ left: RANKED_LEFT_MARGIN, right: 20, top: 8, bottom: 8 }}
          accessibilityLayer
        >
          <CartesianGrid horizontal={false} strokeDasharray="3 4" stroke="var(--border)" />
          <XAxis type="number" allowDecimals={false} tickFormatter={formatAxis} axisLine={false} tickLine={false} />
          <YAxis
            type="category"
            dataKey="label"
            width={labelWidth}
            axisLine={false}
            tickLine={false}
            tickFormatter={(value: string) => (value.length > maxChars ? `${value.slice(0, maxChars - 1)}…` : value)}
          />
          <Tooltip
            formatter={formatValue}
            contentStyle={tooltipStyle}
            cursor={{ fill: 'var(--primary-soft)', opacity: 0.6 }}
          />
          <Bar
            dataKey="count"
            name={unit}
            fill="var(--primary)"
            isAnimationActive={false}
            radius={[0, 5, 5, 0]}
            maxBarSize={22}
          />
        </BarChart>
      }
    />
  )
}
