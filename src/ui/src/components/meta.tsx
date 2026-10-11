import { AlertTriangle } from 'lucide-react'
import type { components } from '@/lib/api/schema'
import { formatDate } from '@/lib/format'
import { STUDY_PERIOD } from '@/lib/study-period'

type Meta = components['schemas']['Meta']
type Coverage = components['schemas']['Coverage']

/** Період дослідження й дата отримання даних; дату показуємо лише коли вона відома. */
export function DatasetStamp({ meta }: { meta: Meta }) {
  return (
    <p className="text-xs leading-6 text-muted-foreground">
      Період дослідження: з {formatDate(STUDY_PERIOD.from)} по {formatDate(STUDY_PERIOD.to)}
      {meta.source_time.observed_at && <> · Дані отримано {formatDate(meta.source_time.observed_at)}</>}
    </p>
  )
}

/** Попередження про неповні дані: доступні факти показуються, відсутні не стають нулями. */
export function CoverageNotice({ coverage }: { coverage: Coverage }) {
  if (coverage.status === 'complete') return null
  return (
    <div
      role="status"
      className="flex gap-3 rounded-xl border border-attention/30 bg-attention-soft p-4 text-sm leading-6"
    >
      <AlertTriangle aria-hidden="true" className="mt-1 size-4 shrink-0 text-attention" />
      <p>
        Частина даних недоступна: {coverage.reason ?? 'причина не вказана'}. Наявні факти показано. Відсутні значення не
        означають нуль.
      </p>
    </div>
  )
}
