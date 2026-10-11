import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router'
import { ArrowRight, FileSearch } from 'lucide-react'
import { CoverageNotice, DatasetStamp } from '@/components/meta'
import { EmptyState, ErrorState, LoadingState, StorageUnavailableState, UnpublishedState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { api } from '@/lib/api/client'
import { ApiFailure, isDatasetUnpublished, isStorageUnavailable, unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import { formatCount, formatDate, formatMoney, formatCompactMoney } from '@/lib/format'
import { useDictionary } from '@/features/tenders/dictionary'
import { ReferenceBadge } from '@/features/tenders/reference-badge'
import { formatPercent, tenderSubline, tenderTitle } from '@/features/tenders/format'
import { buyerPageHref, tenderDrawerHref } from '@/features/tenders/links'
import { isStratified } from '@/features/tenders/ranking'
import { BuyerName } from '@/features/buyers/buyer-name'
import { WatchlistSummaryCard } from '@/features/watchlist/watchlist-summary-card'

type BuyerSummary = components['schemas']['BuyerSummary']
type TenderSummary = components['schemas']['TenderSummary']

// Скільки процедур показує огляд; повний перелік у стрічці.
const FEED_PREVIEW_LIMIT = 10

export function DashboardPage() {
  const queryClient = useQueryClient()
  const overview = useQuery({
    queryKey: ['stats', 'overview', 'UAH'],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/stats/overview', {
          params: { query: { currency: 'UAH' } },
        }),
      ),
  })
  // Панелі читають той самий знімок, що й KPI, щоб не змішувати dataset.
  const datasetId = overview.data?.meta.dataset_id ?? null
  // Без розбиття на групи схожих закупівель позиції в групі немає, тож стрічка йде за внутрішнім балом.
  const stratified = isStratified(overview.data?.meta)
  // Повтор починається з огляду: новий знімок змінить ключі панелей.
  const onRetry = () => {
    void queryClient.invalidateQueries({
      queryKey: ['stats', 'overview', 'UAH'],
    })
  }

  const buyers = useQuery({
    queryKey: ['buyers', 'priority', datasetId],
    enabled: datasetId !== null,
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/buyers', {
          params: {
            query: {
              dataset_id: datasetId,
              population: 'scored',
              sort: 'priority',
              limit: 5,
            },
          },
        }),
      ),
  })

  const feed = useQuery({
    queryKey: ['tenders', 'preview', datasetId, stratified],
    enabled: datasetId !== null,
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/tenders', {
          params: {
            query: {
              dataset_id: datasetId,
              population: 'scored',
              sort: stratified ? 'percentile_desc' : 'score_desc',
              limit: FEED_PREVIEW_LIMIT,
            },
          },
        }),
      ),
  })

  if (overview.isPending) return <LoadingState />
  if (overview.isError) {
    const failure = overview.error instanceof ApiFailure ? overview.error : null
    if (isDatasetUnpublished(failure)) return <UnpublishedState subject="Огляд" />
    if (isStorageUnavailable(failure)) {
      return (
        <StorageUnavailableState
          onRetry={() => void overview.refetch()}
          correlationId={failure?.correlationId ?? null}
        />
      )
    }
    return <ErrorState onRetry={() => void overview.refetch()} correlationId={failure?.correlationId ?? null} />
  }

  const { data, meta } = overview.data
  const topAmount = data.amounts[0] ?? null

  return (
    <div className="space-y-8">
      <div className="space-y-3">
        <div>
          <h1>Огляд закупівель</h1>
          <p className="page-description">
            Почніть із загальної картини й оберіть процедури, які варто переглянути першими.
          </p>
        </div>
        <DatasetStamp meta={meta} />
      </div>

      <section aria-label="Ключові показники" className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Kpi
          label="Завершені процедури"
          value={formatCount(data.n_catalog)}
          hint="Завершені процедури в гривнях з опублікованих даних. Інші валюти не враховано."
        />
        <Kpi
          label="Оцінені моделлю"
          value={formatCount(data.n_scored)}
          hint="Процедури з модельною оцінкою пріоритету."
        />
        <Kpi
          label="Верхній 1% серед схожих за сумою"
          value={formatCount(data.n_top_1pct)}
          hint={
            `Серед ${formatCount(data.n_scored)} оцінених. ` +
            'Верхній 1% визначається окремо в кожній групі схожих за сумою закупівель.'
          }
          attention
        />
        <Kpi
          label="Сума процедур"
          value={formatCompactMoney(topAmount)}
          hint={`Точно: ${formatMoney(topAmount)}. Очікувана вартість у гривнях; інші валюти не враховано.`}
        />
      </section>

      {data.money_coverage.status !== 'complete' && <CoverageNotice coverage={data.money_coverage} />}
      {meta.coverage.status !== 'complete' && <CoverageNotice coverage={meta.coverage} />}

      <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_360px]">
        <section aria-labelledby="priority-title" className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h2 id="priority-title" className="text-lg font-semibold">
                Процедури для перевірки
              </h2>
              <p className="text-sm text-muted-foreground">
                {stratified
                  ? 'Десять процедур, що найвище стоять серед схожих за сумою.'
                  : 'Десять процедур із найвищим внутрішнім балом моделі.'}
              </p>
            </div>
            <Link to="/tenders" className="inline-flex min-h-11 items-center gap-1 text-sm font-semibold text-primary">
              Уся стрічка <ArrowRight aria-hidden="true" className="size-4" />
            </Link>
          </div>
          <FeedPreview state={feed} onRetry={onRetry} stratified={stratified} />
        </section>

        <aside aria-label="Черга за індикаторами, замовники та власні перевірки" className="space-y-8">
          <WatchlistSummaryCard datasetId={datasetId} />

          <section aria-labelledby="buyers-title" className="overflow-hidden rounded-xl border border-border bg-card">
            <div className="border-b border-border px-5 py-4">
              <h2 id="buyers-title" className="text-lg font-semibold">
                Замовники для перевірки
              </h2>
              <p className="mt-1 text-sm leading-6 text-muted-foreground">
                Найбільша частка закупівель у верхньому 1% серед схожих за сумою.
              </p>
            </div>
            <BuyerList state={buyers} onRetry={onRetry} />
            <div className="border-t border-border px-5 py-1">
              <Link to="/buyers" className="inline-flex min-h-11 items-center gap-1 text-sm font-semibold text-primary">
                Усі замовники <ArrowRight aria-hidden="true" className="size-4" />
              </Link>
            </div>
          </section>

          <section
            aria-labelledby="own-cases-title"
            className="space-y-3 rounded-xl border border-primary/25 bg-primary-soft/60 p-5"
          >
            <div className="flex items-center gap-3">
              <span className="grid size-10 shrink-0 place-items-center rounded-full bg-card text-primary">
                <FileSearch aria-hidden="true" className="size-5" />
              </span>
              <h2 id="own-cases-title" className="text-lg font-semibold">
                Мої перевірки
              </h2>
            </div>
            <p className="text-sm leading-6 text-muted-foreground">
              Процедури, які ви взяли в роботу, і ваші висновки. Список бачите лише ви.
            </p>
            <Button asChild variant="outline" className="min-h-11 bg-card">
              <Link to="/cases">Відкрити мої перевірки</Link>
            </Button>
          </section>
        </aside>
      </div>
    </div>
  )
}

function Kpi({
  label,
  value,
  hint,
  attention = false,
}: {
  label: string
  value: string
  hint: string
  attention?: boolean
}) {
  return (
    <Card className="space-y-2 p-4 sm:p-5">
      <p className="text-xs font-semibold text-muted-foreground">{label}</p>
      <p className={`metric-value ${attention ? 'text-attention' : ''}`}>{value}</p>
      <p className="text-xs leading-5 text-muted-foreground">{hint}</p>
    </Card>
  )
}

function FeedPreview({
  state,
  onRetry,
  stratified,
}: {
  state: {
    isPending: boolean
    isError: boolean
    data?: { items: TenderSummary[] }
  }
  onRetry: () => void
  stratified: boolean
}) {
  const dictionary = useDictionary()
  if (state.isPending) return <LoadingState />
  if (state.isError) return <ErrorState onRetry={onRetry} />
  const items = state.data?.items ?? []
  if (items.length === 0) {
    return <EmptyState title="Оцінених процедур поки немає" description="Стрічка з’явиться після публікації оцінок." />
  }
  return (
    <ol className="space-y-3">
      {items.map((tender) => {
        const region = dictionary.regionName(tender.region)
        return (
          <li key={tender.id}>
            <Card className="space-y-2 p-4">
              <p className="text-xs text-muted-foreground">
                {[...tenderSubline(tender, dictionary), formatDate(tender.regime_date), region]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
              <h3 className="break-words font-semibold leading-snug">
                <Link to={tenderDrawerHref(tender.id)} className="hover:text-primary">
                  {tenderTitle(tender)}
                </Link>
              </h3>
              <p className="break-words text-sm text-muted-foreground">{tender.buyer?.name ?? 'Замовник невідомий'}</p>
              <div className="pt-1">
                <ReferenceBadge tender={tender} stratified={stratified} />
              </div>
            </Card>
          </li>
        )
      })}
    </ol>
  )
}

function BuyerList({
  state,
  onRetry,
}: {
  state: {
    isPending: boolean
    isError: boolean
    data?: { items: BuyerSummary[] }
  }
  onRetry: () => void
}) {
  if (state.isPending || state.isError) {
    return <div className="p-4">{state.isPending ? <LoadingState /> : <ErrorState onRetry={onRetry} />}</div>
  }
  const items = state.data?.items ?? []
  if (items.length === 0) {
    return (
      <div className="p-4">
        <EmptyState title="Замовників поки немає" description="Список з’явиться після публікації оцінок." />
      </div>
    )
  }
  return (
    <ul className="divide-y divide-border">
      {items.map((buyer) => (
        <li key={buyer.id} className="px-5 py-4 transition-colors hover:bg-primary-soft/40">
          <BuyerName name={buyer.name ?? 'Назва не вказана'} id={buyer.id} className="font-semibold" />
          <Link
            to={buyerPageHref(buyer.id)}
            aria-label={`Переглянути закупівлі замовника ${buyer.id}`}
            className="mt-1 block rounded-md focus-visible:bg-primary-soft/40"
          >
            <p className="text-xs text-muted-foreground">ЄДРПОУ {buyer.id}</p>
            <p className="mt-2 text-sm tabular-nums">
              {formatCount(buyer.n_top_1pct)} з {formatCount(buyer.n_scored)} оцінених закупівель у верхньому 1%
            </p>
            <p className="text-xs text-muted-foreground">
              Частка з урахуванням обсягу:{' '}
              <span className="font-semibold tabular-nums text-foreground">
                {buyer.smoothed_top_share == null ? 'замало закупівель' : formatPercent(buyer.smoothed_top_share)}
              </span>
            </p>
          </Link>
        </li>
      ))}
    </ul>
  )
}
