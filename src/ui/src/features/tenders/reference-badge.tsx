import { Badge } from '@/components/ui/badge'
import type { components } from '@/lib/api/schema'
import { formatCount } from '@/lib/format'
import { cn } from '@/lib/utils'
import { formatPercent, formatScore } from './format'
import { UNAVAILABLE_REASONS } from './labels'
import { riskToneClass, type RiskTone } from './risk-tone'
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
const BAND_TONES: Record<Band, RiskTone> = {
  A: 'high',
  B: 'medium',
  C: 'low',
}

const BAND_HINTS: Record<Band, string> = {
  A: 'Група A з трьох: серед процедур близької суми ця найбільше нагадує випадки, де аудитори знаходили порушення',
  B: 'Група B з трьох: серед процедур близької суми нагадує такі випадки помірно',
  C: 'Група C з трьох: серед процедур близької суми нагадує такі випадки найменше',
}

/**
 * Порядкова позначка пріоритету: група A-C і місце серед процедур близької суми; це не ймовірність порушення.
 * Сирий бал показується лише з `detailed`, дрібно й з поясненням.
 */
export function ReferenceBadge({
  tender,
  detailed = false,
  stratified = true,
}: {
  tender: Tender
  detailed?: boolean
  // Без груп схожих закупівель групи пріоритету не існують, тож «не визначена» було б шумом у кожному рядку.
  stratified?: boolean
}) {
  if (tender.score === null) {
    if (tender.score_unavailable_reason === 'outside_model_support') return <OutsideModelSupport />
    const reason = tender.score_unavailable_reason
    return (
      <div className="space-y-1">
        <Badge className={riskToneClass('neutral')}>Не оцінено</Badge>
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
          <Badge className={cn('text-sm', riskToneClass(BAND_TONES[band]))} title={BAND_HINTS[band]}>
            Пріоритет {band}
          </Badge>
        ) : (
          stratified && <Badge className={riskToneClass('neutral')}>Група пріоритету не визначена</Badge>
        )}
        {tender.top_1pct && (
          <Badge className={riskToneClass('critical')}>
            {tender.stratum ? 'Верхній 1% серед схожих за сумою' : 'Верхній 1%'}
          </Badge>
        )}
      </div>
      {percentile !== null ? (
        <p className="text-sm" title={stratumLabel ?? undefined}>
          Місце серед схожих за сумою процедур:{' '}
          <span className="font-semibold whitespace-nowrap tabular-nums">{percentileRank(percentile)}-й із 100</span>
        </p>
      ) : (
        <LegacyRank tender={tender} />
      )}
      {tender.stratum && (
        <p className="text-xs text-muted-foreground">
          Група порівняння:{' '}
          {stratumLabel ?? (
            <code className="code-chip" title="Код групи в даних Varta">
              {tender.stratum}
            </code>
          )}
          {tender.stratum_n != null ? ` (${formatCount(tender.stratum_n)} процедур)` : ''}
        </p>
      )}
      {detailed && (
        <p className="text-xs text-muted-foreground">
          Бал моделі: <span className="tabular-nums">{formatScore(tender.score)}</span>. Це не ймовірність порушення, а
          міра схожості на випадки, де аудитори знаходили порушення; порівнювати його можна лише для процедур близької
          суми.
        </p>
      )}
    </div>
  )
}

/** Позиція серед усіх оцінених процедур для даних без груп схожих закупівель; нова шкала її не потребує. */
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
      <Badge className={riskToneClass('neutral')}>Поза областю застосування моделі</Badge>
      <p className="text-xs leading-5 text-muted-foreground">
        Модель оцінює лише процедури з обов’язковим розкриттям у гривні із сумою приблизно від 99,5 тис. до 105 млн грн.
        Ця процедура під ці умови не підпадає, тож бала немає, а в картці показано лише предметні сигнали.
      </p>
    </div>
  )
}
