import { Badge } from '@/components/ui/badge'
import type { components } from '@/lib/api/schema'
import { formatCount } from '@/lib/format'
import { formatPercent, formatScore } from './format'

type Tender = Pick<
  components['schemas']['TenderSummary'],
  | 'score'
  | 'score_unavailable_reason'
  | 'tail_count'
  | 'tail_share'
  | 'top_1pct'
  | 'reference_n'
>

const UNAVAILABLE_REASONS: Record<
  components['schemas']['ScoreReason'],
  string
> = {
  outside_published_cohort: 'Поза опублікованим набором оцінок',
  insufficient_inputs: 'Недостатньо вхідних даних для оцінки',
  not_in_snapshot: 'Немає в поточних даних',
  unknown: 'Причина відсутності оцінки невідома',
}

/** Бал пріоритету з позицією у фіксованій референтній сукупності; це не ймовірність порушення. */
export function ReferenceBadge({ tender }: { tender: Tender }) {
  if (tender.score === null) {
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
  return (
    <div className="space-y-1.5">
      <p className="text-sm">
        Бал пріоритету{' '}
        <span className="font-semibold tabular-nums">
          {formatScore(tender.score)}
        </span>
      </p>
      {tender.top_1pct ? (
        <Badge className="bg-attention-soft text-attention">Верхній 1%</Badge>
      ) : (
        tender.tail_share !== null && (
          <Badge>Верхні {formatPercent(tender.tail_share)}</Badge>
        )
      )}
      {tender.tail_count !== null && (
        <p className="text-xs text-muted-foreground">
          {formatCount(tender.tail_count)} з {formatCount(tender.reference_n)}{' '}
          оцінених мають такий самий або вищий бал
        </p>
      )}
    </div>
  )
}
