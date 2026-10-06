import type { ReactElement } from 'react'
import { ResponsiveContainer } from 'recharts'

/** Адаптивна рамка графіка: ширина за контейнером, щоб 360 px не прокручувались. */
export function ChartFrame({
  label,
  chart,
}: {
  label: string
  chart: ReactElement
}) {
  return (
    <div role="img" aria-label={label} className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        {chart}
      </ResponsiveContainer>
    </div>
  )
}
