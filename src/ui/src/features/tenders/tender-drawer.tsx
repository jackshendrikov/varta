import { useQuery } from '@tanstack/react-query'
import * as Dialog from '@radix-ui/react-dialog'
import { Link } from 'react-router'
import { X } from 'lucide-react'
import { ErrorState, LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import { formatDate, formatMoney } from '@/lib/format'
import { DISCLOSURE_LABELS } from './labels'
import { ReferenceBadge } from './reference-badge'
import { buyerFeedHref } from './links'

type TenderDetail = components['schemas']['TenderDetail']

export function TenderDrawer({
  tenderId,
  datasetId,
  onClose,
  onCloseAutoFocus,
}: {
  tenderId: string
  datasetId: string | null
  onClose: () => void
  onCloseAutoFocus: (event: Event) => void
}) {
  const detail = useQuery({
    queryKey: ['tenders', 'detail', tenderId, datasetId],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/tenders/{id}', {
          params: {
            path: { id: tenderId },
            query: datasetId ? { dataset_id: datasetId } : {},
          },
        }),
      ),
  })

  return (
    <Dialog.Root open onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/45" />
        <Dialog.Content
          className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col gap-6 overflow-y-auto bg-card p-6 shadow-xl sm:p-8"
          onCloseAutoFocus={onCloseAutoFocus}
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <Dialog.Title className="text-lg font-semibold">
                Деталі процедури
              </Dialog.Title>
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
            (detail.error instanceof ApiFailure &&
            detail.error.status === 404 ? (
              <p role="alert" className="text-sm text-attention">
                Процедуру не знайдено в поточних даних.
              </p>
            ) : detail.error instanceof ApiFailure &&
              detail.error.status === 409 ? (
              <p role="alert" className="text-sm text-attention">
                Дані оновилися. Закрийте картку та відкрийте її знову.
              </p>
            ) : (
              <ErrorState
                onRetry={() => void detail.refetch()}
                correlationId={
                  detail.error instanceof ApiFailure
                    ? detail.error.correlationId
                    : null
                }
              />
            ))}
          {detail.data && <TenderFacts tender={detail.data.data} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

function TenderFacts({ tender }: { tender: TenderDetail }) {
  const title = tender.title ?? `Закупівля ${tender.cpv ?? tender.code}`
  return (
    <div className="space-y-6">
      <section className="space-y-2">
        <h3 className="text-base font-semibold leading-snug">{title}</h3>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
          <dt className="text-muted-foreground">Код</dt>
          <dd className="font-mono">{tender.code}</dd>
          <dt className="text-muted-foreground">Дата за регламентом</dt>
          <dd>{formatDate(tender.regime_date)}</dd>
          <dt className="text-muted-foreground">Очікувана вартість</dt>
          <dd className="tabular-nums">
            {tender.tender_value
              ? formatMoney(tender.tender_value)
              : 'Не вказано'}
          </dd>
          <dt className="text-muted-foreground">Розкриття</dt>
          <dd>{DISCLOSURE_LABELS[tender.disclosure]}</dd>
          <dt className="text-muted-foreground">Замовник</dt>
          <dd>
            {tender.buyer ? (
              <Link
                to={buyerFeedHref(tender.buyer.id)}
                className="font-semibold text-primary"
              >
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
        <ReferenceBadge tender={tender} />
        <p className="text-xs leading-6 text-muted-foreground">
          Бал не є ймовірністю порушення. Він лише визначає порядок перегляду.
        </p>
      </section>

      <section aria-labelledby="drawer-threshold" className="space-y-2">
        <h4 id="drawer-threshold" className="text-sm font-semibold">
          Поріг
        </h4>
        <p className="text-sm">
          {tender.threshold.value
            ? formatMoney(tender.threshold.value)
            : (tender.threshold.unavailable_reason ?? 'Поріг не визначено')}
        </p>
      </section>
    </div>
  )
}
