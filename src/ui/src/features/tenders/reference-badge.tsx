import { Badge } from '@/components/ui/badge'
import type { components } from '@/lib/api/schema'
import { formatCount } from '@/lib/format'
import { cn } from '@/lib/utils'
import { formatPercent, formatScore } from './format'
import { UNAVAILABLE_REASONS } from './labels'
import { describeStratum, percentileRank } from './stratum'

type Tender = Pick<
  components['schemas']['TenderSummary'],
  | 'score'
  | 'score_unavailable_reason'
  | 'tail_count'
  | 'tail_share'
  | 'top_1pct'
  | 'reference_n'
  | 'stratum'
  | 'stratum_n'
  | 'stratum_percentile'
  | 'priority_band'
>

type Band = components['schemas']['PriorityBand']

// Колір лише доповнює літеру групи, тому значок читається й без нього.
const BAND_TONES: Record<Band, string> = {
  A: 'status-attention',
  B: 'status-info',
  C: 'status-neutral',
}

const BAND_HINTS: Record<Band, string> = {
  A: 'Група A з трьох: найвищий пріоритет у своїй страті',
  B: 'Група B з трьох: середній пріоритет у своїй страті',
  C: 'Група C з трьох: найнижчий пріоритет у своїй страті',
}

/**
 * Порядкова позначка пріоритету: група A–C і місце в страті; це не ймовірність порушення.
 * Сирий бал показується лише з `detailed`, дрібно й з поясненням.
 */
export function ReferenceBadge({
  tender,
  detailed = false,
  stratified = true,
}: {
  tender: Tender
  detailed?: boolean
  // Без страт групи не існують, тож «не визначена» було б шумом у кожному рядку.
  stratified?: boolean
}) {
  if (tender.score === null) {
    if (tender.score_unavailable_reason === 'outside_model_support') return <OutsideModelSupport />
    const reason = tender.score_unavailable_reason
    return (
      <div className="space-y-1">
        <Badge>Не оцінено</Badge>
        <p className="text-xs text-muted-foreground">
          {reason ? UNAVAILABLE_REASONS[reason] : UNAVAILABLE_REASONS.unknown}
        </p>
      </div>
    )
  }

  const band = tender.priority_band ?? null
  const percentile = tender.stratum_percentile ?? null
  const stratumLabel = describeStratum(tender.stratum)

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        {band ? (
          <Badge className={cn('text-sm', BAND_TONES[band])} title={BAND_HINTS[band]}>
            Пріоритет {band}
          </Badge>
        ) : (
          stratified && <Badge>Група пріоритету не визначена</Badge>
        )}
        {tender.top_1pct && (
          <Badge className="bg-attention-soft text-attention">
            {stratumLabel ? 'Верхній 1% у страті' : 'Верхній 1%'}
          </Badge>
        )}
      </div>
      {percentile !== null ? (
        <p className="text-sm" title={stratumLabel ?? undefined}>
          Процентиль у страті: <span className="font-semibold tabular-nums">{percentileRank(percentile)}-й із 100</span>
        </p>
      ) : (
        <LegacyRank tender={tender} />
      )}
      {stratumLabel && (
        <p className="text-xs text-muted-foreground">
          Страта: {stratumLabel}
          {tender.stratum_n != null ? `, ${formatCount(tender.stratum_n)} процедур` : ''}
        </p>
      )}
      {detailed && (
        <p className="text-xs text-muted-foreground">
          Внутрішнє значення моделі: <span className="tabular-nums">{formatScore(tender.score)}</span>. Це не
          ймовірність і не порівнюється між стратами.
        </p>
      )}
    </div>
  )
}

/** Позиція в усій референтній сукупності для даних без страт; нова шкала її не потребує. */
function LegacyRank({ tender }: { tender: Tender }) {
  if (tender.tail_share === null) return null
  return (
    <div className="space-y-1">
      <Badge>Верхні {formatPercent(tender.tail_share)}</Badge>
      {tender.tail_count !== null && (
        <p className="text-xs text-muted-foreground">
          {formatCount(tender.tail_count)} з {formatCount(tender.reference_n)} оцінених мають такий самий або вищий бал
        </p>
      )}
    </div>
  )
}

/** Окремий стан: модель не застосовується, тож порожнє поле замінено поясненням. */
function OutsideModelSupport() {
  return (
    <div className="space-y-1.5 rounded-lg border border-border bg-muted/40 p-3">
      <Badge className="status-neutral">Поза областю застосування моделі</Badge>
      <p className="text-xs leading-5 text-muted-foreground">
        Розкриття добровільне або сума поза діапазоном навчання моделі. Модельного бала немає — у картці показано лише
        предметні сигнали.
      </p>
    </div>
  )
}
