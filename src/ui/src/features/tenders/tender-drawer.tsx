import * as Dialog from '@radix-ui/react-dialog'
import { Link } from 'react-router'
import { ArrowUpRight, X } from 'lucide-react'
import { ErrorState, LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { ApiFailure } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import { formatDate, formatMoney } from '@/lib/format'
import { DISCLOSURE_LABELS } from './labels'
import { ReferenceBadge } from './reference-badge'
import { SubjectSignals } from './subject-signals'
import { LegalContext } from './legal-context'
import { QueuePlacement, RuleList } from '@/features/watchlist/indicator-badges'
import { buyerPageHref, tenderPageHref } from './links'
import { useTenderDetail } from '@/features/tender-detail/use-tender-detail'
import { tenderTitle } from './format'
import { useDictionary } from './dictionary'

type TenderDetail = components['schemas']['TenderDetail']

export function TenderDrawer({
  tenderId,
  onClose,
  onCloseAutoFocus,
}: {
  tenderId: string
  onClose: () => void
  onCloseAutoFocus: (event: Event) => void
}) {
  const detail = useTenderDetail(tenderId)

  return (
    <Dialog.Root open onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/45" />
        <Dialog.Content
          className={
            'fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col gap-6 ' +
            'overflow-y-auto bg-card p-6 shadow-xl sm:p-8'
          }
          onCloseAutoFocus={onCloseAutoFocus}
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <Dialog.Title className="text-lg font-semibold">Деталі процедури</Dialog.Title>
              <Dialog.Description className="text-xs text-muted-foreground">
                Короткі реквізити з поточних даних.
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <Button variant="ghost" size="icon" aria-label="Закрити">
                <X />
              </Button>
            </Dialog.Close>
          </div>

          {detail.isPending && <LoadingState />}
          {detail.isError &&
            (detail.error instanceof ApiFailure && detail.error.status === 404 ? (
              <p role="alert" className="text-sm text-attention">
                Процедуру не знайдено в поточних даних.
              </p>
            ) : detail.error instanceof ApiFailure && detail.error.status === 409 ? (
              <p role="alert" className="text-sm text-attention">
                Дані оновилися. Закрийте картку та відкрийте її знову.
              </p>
            ) : (
              <ErrorState
                onRetry={() => void detail.refetch()}
                correlationId={detail.error instanceof ApiFailure ? detail.error.correlationId : null}
              />
            ))}
          {detail.data && <TenderFacts tender={detail.data.data} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

function TenderFacts({ tender }: { tender: TenderDetail }) {
  const dictionary = useDictionary()
  const region = dictionary.regionName(tender.region)
  const subject = dictionary.cpvName(tender.cpv)
  return (
    <div className="space-y-6">
      <section className="space-y-2">
        <h3 className="break-words text-base font-semibold leading-snug">{tenderTitle(tender)}</h3>
        {/* На вузькому екрані підпис стоїть над значенням, щоб довгі значення не розривалися. */}
        <dl className="grid grid-cols-1 gap-x-4 text-sm [&>dd]:mb-2 sm:grid-cols-[auto_1fr] sm:gap-y-2 sm:[&>dd]:mb-0">
          {tender.title && (
            <>
              <dt className="text-muted-foreground">Код</dt>
              <dd className="font-mono">{tender.code}</dd>
            </>
          )}
          {tender.cpv && (
            <>
              <dt className="text-muted-foreground">Предмет (CPV)</dt>
              <dd>
                <code className="code-chip">{tender.cpv}</code>
                {subject && <span className="ml-2">{subject}</span>}
              </dd>
            </>
          )}
          {region && (
            <>
              <dt className="text-muted-foreground">Регіон замовника</dt>
              <dd>{region}</dd>
            </>
          )}
          <dt className="text-muted-foreground">Дата процедури</dt>
          <dd>{formatDate(tender.regime_date)}</dd>
          <dt className="text-muted-foreground">Очікувана вартість</dt>
          <dd className="tabular-nums">{tender.tender_value ? formatMoney(tender.tender_value) : 'Не вказано'}</dd>
          <dt className="text-muted-foreground">Розкриття</dt>
          <dd>{DISCLOSURE_LABELS[tender.disclosure]}</dd>
          <dt className="text-muted-foreground">Замовник</dt>
          <dd>
            {tender.buyer ? (
              <Link to={buyerPageHref(tender.buyer.id)} className="font-semibold text-primary">
                {tender.buyer.name ?? 'Назва не вказана'}
              </Link>
            ) : (
              'Замовник невідомий'
            )}
          </dd>
        </dl>
      </section>

      <section aria-labelledby="drawer-score" className="space-y-2">
        <h4 id="drawer-score" className="text-sm font-semibold">
          Пріоритет перевірки
        </h4>
        <ReferenceBadge tender={tender} detailed />
        {tender.score === null && <QueuePlacement level={tender.indicator_level} rules={tender.watchlist_rules} />}
        {tender.score !== null && (
          <p className="text-xs leading-6 text-muted-foreground">
            Група й місце лише впорядковують перегляд серед схожих за сумою процедур. Це не ймовірність порушення.
          </p>
        )}
      </section>

      <section aria-labelledby="drawer-signals" className="space-y-2">
        <h4 id="drawer-signals" className="text-sm font-semibold">
          Предметні індикатори
        </h4>
        {tender.score !== null && <RuleList rules={tender.watchlist_rules ?? []} />}
        <SubjectSignals signals={tender.subject_signals} primary={tender.score === null} />
      </section>

      <section aria-labelledby="drawer-threshold" className="space-y-2">
        <h4 id="drawer-threshold" className="text-sm font-semibold">
          Правовий контекст
        </h4>
        <LegalContext
          legal={tender.legal_context}
          reason={tender.legal_context_unavailable_reason}
          threshold={tender.threshold}
          compact
        />
      </section>

      <div className="flex justify-center">
        <Button asChild variant="outline" className="min-h-11">
          <Link to={tenderPageHref(tender.id)}>
            <ArrowUpRight aria-hidden="true" />
            Відкрити повну картку
          </Link>
        </Button>
      </div>
    </div>
  )
}
