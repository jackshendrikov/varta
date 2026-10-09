import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame } from '@/components/charts/chart-frame'
import { formatCount } from '@/lib/format'
import type { ConcentrationChartRow, MonthlyChartRow } from './chart-data'

/** Стовпчики кількості процедур; непостережений місяць не має стовпчика. */
export function MonthlyChart({ rows }: { rows: MonthlyChartRow[] }) {
  return (
    <ChartFrame
      label="Кількість процедур по місяцях"
      chart={
        <BarChart data={rows} accessibilityLayer margin={{ right: 12, left: -12, bottom: 8 }}>
          <CartesianGrid vertical={false} strokeDasharray="3 4" stroke="var(--border)" />
          <XAxis dataKey="label" axisLine={false} tickLine={false} minTickGap={24} tickMargin={12} />
          <YAxis allowDecimals={false} axisLine={false} tickLine={false} />
          <Tooltip
            formatter={(value) => formatCount(typeof value === 'number' ? value : null)}
            cursor={{ fill: 'var(--primary-soft)' }}
          />
          <Bar
            dataKey="count"
            name="Процедур"
            fill="var(--primary)"
            isAnimationActive={false}
            radius={[5, 5, 0, 0]}
            maxBarSize={32}
          />
        </BarChart>
      }
    />
  )
}

/** Лінії індексу концентрації й частки найбільшого постачальника; неповні місяці розривають лінію. */
export function ConcentrationChart({ rows }: { rows: ConcentrationChartRow[] }) {
  return (
    <ChartFrame
      label="Індекс концентрації (HHI) і частка найбільшого постачальника по місяцях"
      chart={
        <LineChart data={rows} accessibilityLayer margin={{ right: 12, left: -12, bottom: 8 }}>
          <CartesianGrid vertical={false} strokeDasharray="3 4" stroke="var(--border)" />
          <XAxis dataKey="label" axisLine={false} tickLine={false} minTickGap={24} tickMargin={12} />
          <YAxis domain={[0, 1]} axisLine={false} tickLine={false} />
          <Tooltip
            formatter={(value) =>
              typeof value === 'number' ? value.toLocaleString('uk-UA', { maximumFractionDigits: 3 }) : 'Немає даних'
            }
          />
          <Legend />
          <Line
            type="linear"
            dataKey="hhi"
            name="Індекс концентрації (HHI)"
            stroke="var(--primary)"
            strokeWidth={2.5}
            dot={false}
            activeDot={{ r: 5 }}
            connectNulls={false}
            isAnimationActive={false}
          />
          <Line
            type="linear"
            dataKey="topShare"
            name="Частка найбільшого постачальника"
            stroke="#6685c5"
            strokeWidth={2.5}
            dot={false}
            activeDot={{ r: 5 }}
            connectNulls={false}
            isAnimationActive={false}
          />
        </LineChart>
      }
    />
  )
}
