import { Link, useParams } from 'react-router'
import { ArrowLeft } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { EmptyState, ErrorState, LoadingState } from '@/components/states'
import { ReferenceBadge } from '@/features/tenders/reference-badge'
import { buyerPageHref, tenderPageHref } from '@/features/tenders/links'
import { ApiFailure } from '@/lib/api/errors'
import { formatDate } from '@/lib/format'
import { CaseView } from './case-workspace'
import { useCase } from './use-cases'
import { useDictionary } from '@/features/tenders/dictionary'
import { tenderSubline, tenderTitle } from '@/features/tenders/format'

export function CasePage() {
  const { id = '' } = useParams()
  const item = useCase(id)
  const dictionary = useDictionary()

  if (item.isPending) return <LoadingState />
  if (item.isError) {
    if (item.error instanceof ApiFailure && item.error.status === 404) {
      return (
        <EmptyState
          title="Перевірку не знайдено"
          description="Її немає серед ваших перевірок. Перегляньте список і оберіть наявну."
        >
          <Button asChild variant="outline">
            <Link to="/cases">До моїх перевірок</Link>
          </Button>
        </EmptyState>
      )
    }
    return (
      <ErrorState
        correlationId={item.error instanceof ApiFailure ? item.error.correlationId : null}
        onRetry={() => void item.refetch()}
      />
    )
  }

  const caseItem = item.data
  const tender = caseItem.evidence_snapshot.artifact.tender
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <Button asChild variant="ghost" className="-ml-3 min-h-11">
        <Link to="/cases">
          <ArrowLeft aria-hidden="true" /> До моїх перевірок
        </Link>
      </Button>
      <div>
        <p className="eyebrow">Моя перевірка</p>
        <h1 className="break-words">{tenderTitle(tender)}</h1>
        <p className="page-description text-sm">{tenderSubline(tender, dictionary).join(' · ')}</p>
      </div>
      <Card className="space-y-3">
        <h2 className="font-semibold">Знімок процедури</h2>
        <p className="text-sm text-muted-foreground">
          {tender.buyer ? (
            <>
              {tender.buyer.name ?? 'Назва замовника не вказана'},{' '}
              <Link to={buyerPageHref(tender.buyer.id)} className="text-primary underline underline-offset-4">
                профіль
              </Link>
            </>
          ) : (
            'Замовник невідомий'
          )}
          . Дата процедури: {formatDate(tender.regime_date)}.
        </p>
        <ReferenceBadge tender={tender} />
        <Link to={tenderPageHref(tender.id)} className="text-sm text-primary underline-offset-4 hover:underline">
          Відкрити поточну картку процедури
        </Link>
      </Card>
      <Card className="space-y-4">
        <h2 className="font-semibold">Висновок експерта</h2>
        <CaseView caseItem={caseItem} refreshing={item.isFetching} />
      </Card>
    </div>
  )
}
