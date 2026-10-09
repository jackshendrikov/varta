import { useId, useState, type KeyboardEvent } from 'react'
import { Download, Info } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { ApiFailure } from '@/lib/api/errors'
import { formatCount } from '@/lib/format'
import { cn } from '@/lib/utils'
import { EXPORT_MAX_ROWS, useTenderExport, type ExportCompleteness } from './export-csv'
import type { TenderFilters } from './filters'

/** Текст помилки вивантаження за статусом; сирі повідомлення сервера не показуємо. */
function describeFailure(error: unknown): string {
  if (!(error instanceof ApiFailure)) return 'Вивантаження перервано. Файл не збережено, спробуйте ще раз.'
  switch (error.status) {
    case 429:
      return `Забагато вивантажень. Спробуйте через ${error.retryAfterSeconds ?? 'кілька'} с.`
    case 503:
      return 'Вивантаження зараз недоступне або відбір надто важкий. Звузьте фільтри й спробуйте ще раз.'
    case 409:
      return 'Дані оновилися. Оновіть стрічку і повторіть вивантаження.'
    case 422:
      return 'Ця комбінація фільтрів не підтримується. Змініть фільтри.'
    case 401:
      return 'Сесію завершено. Увійдіть знову.'
    default:
      return 'Не вдалося підготувати файл. Спробуйте ще раз.'
  }
}

const INCOMPLETE_MESSAGES: Record<Exclude<ExportCompleteness, 'complete'>, string> = {
  rows: `Файл усічено до ${formatCount(EXPORT_MAX_ROWS)} рядків. Звузьте фільтри, щоб отримати решту.`,
  time: 'Файл неповний: вивантаження зупинено за ліміт часу. Звузьте фільтри, щоб отримати всі рядки.',
}

/**
 * Кнопка CSV для поточної вибірки стрічки; активна лише коли є результати.
 * Пояснення про ліміт і порядок живе в підказці: вона з'являється при наведенні й фокусі,
 * а кнопка «i» відкриває її на дотик.
 * Повертає кнопки й рядок стану, які укладаються в загальний ряд дій батьківського контейнера.
 */
export function TenderExportControl({
  filters,
  stratified,
  datasetId,
  disabled,
}: {
  filters: TenderFilters
  stratified: boolean
  datasetId: string | null
  disabled: boolean
}) {
  const exporter = useTenderExport(filters, { stratified, datasetId })
  const tipId = useId()
  const [pinned, setPinned] = useState(false)

  function closeOnEscape(event: KeyboardEvent) {
    if (event.key === 'Escape') setPinned(false)
  }

  return (
    <>
      <div className="group relative flex items-center gap-1" onKeyDown={closeOnEscape}>
        <Button
          variant="outline"
          disabled={disabled || exporter.isPending}
          aria-busy={exporter.isPending}
          aria-describedby={tipId}
          onClick={() => exporter.mutate()}
        >
          <Download aria-hidden="true" />
          {exporter.isPending ? 'Готуємо файл…' : 'Завантажити CSV'}
        </Button>
        <button
          type="button"
          aria-label="Про вивантаження"
          aria-expanded={pinned}
          onClick={() => setPinned((value) => !value)}
          onBlur={() => setPinned(false)}
          className={cn(
            'inline-flex size-11 items-center justify-center rounded-lg',
            'text-muted-foreground hover:text-foreground',
          )}
        >
          <Info className="size-4" aria-hidden="true" />
        </button>
        <span
          id={tipId}
          role="tooltip"
          className={cn(
            'absolute left-0 top-full z-20 mt-1 w-72 max-w-[calc(100vw-2rem)] rounded-lg border border-border',
            'bg-card p-3 text-xs leading-relaxed text-foreground shadow-lg',
            pinned ? 'visible' : 'invisible group-focus-within:visible group-hover:visible',
          )}
        >
          До {formatCount(EXPORT_MAX_ROWS)} рядків за поточними фільтрами й порядком. Для складних відборів обмеження
          «від одного замовника» у файлі не діє.
        </span>
      </div>
      {exporter.isError && (
        <p role="alert" className="basis-full text-sm text-attention">
          {describeFailure(exporter.error)}
        </p>
      )}
      {exporter.isSuccess && (
        <div role="status" className="basis-full space-y-0.5 text-sm">
          <p>Файл збережено.</p>
          {exporter.data.completeness !== 'complete' && (
            <p className="text-attention">{INCOMPLETE_MESSAGES[exporter.data.completeness]}</p>
          )}
          {exporter.data.perBuyerDropped && (
            <p className="text-muted-foreground">Обмеження за замовником у файлі не застосовано.</p>
          )}
        </div>
      )}
    </>
  )
}
