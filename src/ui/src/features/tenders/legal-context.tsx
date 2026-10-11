import type { ReactNode } from 'react'
import type { components } from '@/lib/api/schema'
import { formatDate, formatMoney } from '@/lib/format'
import { cn } from '@/lib/utils'
import { formatShareOfThreshold } from '@/features/watchlist/rules'

type Legal = components['schemas']['LegalContext']
type Threshold = components['schemas']['Threshold']

function sentence(text: string): string {
  const trimmed = text.trim()
  const lowered = trimmed.charAt(0).toLocaleLowerCase('uk-UA') + trimmed.slice(1)
  return /[.!?]$/.test(lowered) ? lowered : `${lowered}.`
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <dt className="text-muted-foreground">{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

/**
 * Норма, що діяла для суми процедури на її дату: поріг, вимога, режим оприлюднення й джерело.
 * Без норми показує причину від API, а не порожнє поле; контрольна сума довідника лишається в API.
 */
export function LegalContext({
  legal,
  reason,
  threshold,
  compact = false,
}: {
  legal: Legal | null | undefined
  reason: string | null | undefined
  threshold: Threshold
  compact?: boolean
}) {
  if (!legal) {
    return (
      <div className="space-y-1.5 text-sm leading-6">
        <p>{reason ? `Норму не визначено: ${sentence(reason)}` : 'Норму для цієї процедури не визначено.'}</p>
        <p className="text-muted-foreground">
          Застосований поріг:{' '}
          {threshold.value
            ? formatMoney(threshold.value)
            : sentence(threshold.unavailable_reason ?? 'Поріг не визначено')}
        </p>
      </div>
    )
  }
  const knownObligation = legal.obligation_label !== legal.obligation
  return (
    <div className="space-y-3">
      <dl className={cn(compact ? 'grid gap-3 text-sm' : 'detail-facts')}>
        <Row label="Поріг діапазону">
          <span className="tabular-nums">{formatMoney(legal.threshold)}</span>
        </Row>
        <Row label="Діапазон сум">
          <span className="tabular-nums">
            від {formatMoney(legal.range.lower)}
            {legal.range.upper
              ? ` до ${formatMoney(legal.range.upper)}, верхню межу не включено`
              : ', верхньої межі немає'}
          </span>
        </Row>
        <Row label="Вимога до закупівлі">
          {knownObligation ? (
            legal.obligation_label
          ) : (
            <>
              <code className="code-chip">{legal.obligation}</code>{' '}
              <span className="text-xs text-muted-foreground">код довідника без назви</span>
            </>
          )}
        </Row>
        <Row label="Режим оприлюднення">{legal.disclosure_label}</Row>
        <Row label="Сума відносно порога">
          {legal.value_to_threshold_ratio !== null && legal.ratio_threshold
            ? `Очікувана вартість становить ${formatShareOfThreshold(legal.value_to_threshold_ratio)} порога ` +
              formatMoney(legal.ratio_threshold)
            : 'Не визначено'}
        </Row>
        <Row label="Період дії норми">
          {`з ${formatDate(legal.valid_from)}`}
          {legal.valid_to ? ` по ${formatDate(legal.valid_to)}` : ', кінцевої дати в довіднику немає'}
        </Row>
        <Row label="Нормативний акт">
          {legal.legal_article ? `${legal.legal_source}, ${legal.legal_article}` : legal.legal_source}
        </Row>
      </dl>
      <p className="text-xs leading-5 text-muted-foreground">
        Норму визначено за датою процедури й сумою як опубліковано, без приведення до суми без ПДВ. Норма описує вимогу
        до закупівлі такого розміру і не означає, що її порушено.
      </p>
    </div>
  )
}
