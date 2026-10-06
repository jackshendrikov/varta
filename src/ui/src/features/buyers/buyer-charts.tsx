import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, Tooltip, XAxis, YAxis } from 'recharts'
import { ChartFrame } from '@/components/charts/chart-frame'
import type { ConcentrationChartRow, MonthlyChartRow } from './chart-data'

/** Стовпчики кількості процедур; непостережений місяць не має стовпчика. */
export function MonthlyChart({ rows }: { rows: MonthlyChartRow[] }) {
  return (
    <ChartFrame
      label="Кількість процедур по місяцях"
      chart={
        <BarChart data={rows} accessibilityLayer={false}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="label" />
          <YAxis allowDecimals={false} />
          <Tooltip />
          <Bar dataKey="count" name="Процедур" fill="var(--primary)" isAnimationActive={false} />
        </BarChart>
      }
    />
  )
}

/** Лінії HHI і частки топ-постачальника; цензуровані точки розривають лінію. */
export function ConcentrationChart({ rows }: { rows: ConcentrationChartRow[] }) {
  return (
    <ChartFrame
      label="HHI і частка топ-постачальника по місяцях"
      chart={
        <LineChart data={rows} accessibilityLayer={false}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="label" />
          <YAxis domain={[0, 1]} />
          <Tooltip />
          <Legend />
          <Line
            type="monotone"
            dataKey="hhi"
            name="HHI"
            stroke="var(--primary)"
            connectNulls={false}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="topShare"
            name="Частка топ-постачальника"
            stroke="var(--muted-foreground)"
            connectNulls={false}
            isAnimationActive={false}
          />
        </LineChart>
      }
    />
  )
}
