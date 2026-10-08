import { Link } from 'react-router'
import { Button } from '@/components/ui/button'
import { formatDate, formatMoney } from '@/lib/format'
import type { components } from '@/lib/api/schema'
import { ReferenceBadge } from './reference-badge'
import { CATEGORY_LABELS, DISCLOSURE_LABELS } from './labels'
import { tenderPageHref } from './links'

export type TenderSummary = components['schemas']['TenderSummary']

/** Рядок стрічки процедур; назва веде до картки, кнопка відкриває короткий перегляд. */
export function TenderRow({
  tender,
  onOpen,
  stratified = true,
}: {
  tender: TenderSummary
  onOpen: (id: string, trigger: HTMLButtonElement) => void
  stratified?: boolean
}) {
  const title = tender.title ?? `Закупівля ${tender.cpv ?? tender.code}`
  const category = tender.category ? (CATEGORY_LABELS[tender.category] ?? 'Категорія інша') : 'Категорія не вказана'

  return (
    <article
      className={
        'grid gap-5 border-b border-border px-4 py-5 transition-colors hover:bg-primary-soft/30 ' +
        'sm:grid-cols-[minmax(0,1fr)_minmax(180px,auto)] sm:px-5'
      }
    >
      <div className="min-w-0 space-y-1.5">
        <p className="text-xs text-muted-foreground">
          <span className="font-mono">{tender.code}</span> · {formatDate(tender.regime_date)}
        </p>
        <h3 className="break-words text-base font-semibold leading-snug">
          <Link to={tenderPageHref(tender.id)} className="hover:underline">
            {title}
          </Link>
        </h3>
        <p className="text-sm text-muted-foreground">
          {tender.buyer ? (
            <>
              {tender.buyer.name ?? 'Назва замовника не вказана'}{' '}
              <span className="font-mono text-xs">({tender.buyer.id})</span>
            </>
          ) : (
            'Замовник невідомий'
          )}
        </p>
        <p className="text-xs text-muted-foreground">
          {category}
          {tender.cpv ? ` · CPV ${tender.cpv}` : ''} · {DISCLOSURE_LABELS[tender.disclosure]}
        </p>
      </div>
      <div className="flex flex-col gap-3 sm:items-end sm:text-right">
        <p className="text-base font-semibold tabular-nums">
          {tender.tender_value ? formatMoney(tender.tender_value) : 'Сума не вказана'}
        </p>
        <ReferenceBadge tender={tender} stratified={stratified} />
        <Button
          variant="outline"
          className="min-h-11 self-start sm:self-end"
          aria-label={`Деталі: ${title}`}
          onClick={(event) => onOpen(tender.id, event.currentTarget)}
        >
          Деталі
        </Button>
      </div>
    </article>
  )
}
