import type { ReactElement } from 'react'
import { ResponsiveContainer } from 'recharts'

/** Адаптивна рамка графіка: ширина за контейнером, щоб 360 px не прокручувались. */
export function ChartFrame({ label, chart, height }: { label: string; chart: ReactElement; height?: number }) {
  return (
    <div role="img" aria-label={label} className="chart-surface" style={height ? { height } : undefined}>
      <ResponsiveContainer width="100%" height="100%">
        {chart}
      </ResponsiveContainer>
    </div>
  )
}
