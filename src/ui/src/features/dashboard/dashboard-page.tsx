import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router'
import { ArrowRight, FileSearch } from 'lucide-react'
import { CoverageNotice, DatasetStamp } from '@/components/meta'
import { EmptyState, ErrorState, LoadingState } from '@/components/states'
import { Card } from '@/components/ui/card'
import { api } from '@/lib/api/client'
import { ApiFailure, unwrap } from '@/lib/api/errors'
import type { components } from '@/lib/api/schema'
import { formatCount, formatMoney, formatCompactMoney } from '@/lib/format'
import { ReferenceBadge } from '@/features/tenders/reference-badge'
import { formatPercent } from '@/features/tenders/format'
import { buyerPageHref, tenderDrawerHref } from '@/features/tenders/links'
import { isStratified } from '@/features/tenders/ranking'

type BuyerSummary = components['schemas']['BuyerSummary']
type TenderSummary = components['schemas']['TenderSummary']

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
  // Без страт у публікації процентилів немає, тож стрічка йде за внутрішнім балом.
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
              limit: 8,
            },
          },
        }),
      ),
  })

  if (overview.isPending) return <LoadingState />
  if (overview.isError) {
    const failure = overview.error instanceof ApiFailure ? overview.error : null
    if (failure?.status === 503) {
      return (
        <EmptyState
          title="Дані ще не опубліковано"
          description="Огляд з’явиться після публікації даних. Тут не показуються тестові чи попередні числа."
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
          <p className="eyebrow">Огляд</p>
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
          label="Верхній 1% у стратах"
          value={formatCount(data.n_top_1pct)}
          hint={`З ${formatCount(data.n_scored)} оцінених. Верхній 1% визначається окремо в кожній страті.`}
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
                  ? 'Вісім процедур із найвищим процентилем у своїй страті.'
                  : 'Вісім процедур із найвищим внутрішнім балом моделі.'}
              </p>
            </div>
            <Link to="/tenders" className="inline-flex min-h-11 items-center gap-1 text-sm font-semibold text-primary">
              Уся стрічка <ArrowRight aria-hidden="true" className="size-4" />
            </Link>
          </div>
          <FeedPreview state={feed} onRetry={onRetry} stratified={stratified} />
        </section>

        <aside aria-label="Замовники та власні перевірки" className="space-y-6">
          <section aria-labelledby="buyers-title" className="space-y-3">
            <div>
              <h2 id="buyers-title" className="text-lg font-semibold">
                Замовники для перевірки
              </h2>
              <p className="text-sm text-muted-foreground">Вища згладжена частка верхнього 1% — вища позиція.</p>
            </div>
            <BuyerList state={buyers} onRetry={onRetry} />
          </section>

          <Card className="space-y-3">
            <div className="flex items-start gap-3">
              <FileSearch aria-hidden="true" className="mt-1 size-5 shrink-0 text-primary" />
              <div>
                <h2 className="font-semibold">Мої перевірки</h2>
                <p className="mt-1 text-sm leading-7 text-muted-foreground">
                  Процедури, які ви взяли в роботу, і ваші висновки. Список приватний.
                </p>
                <Link to="/cases" className="mt-2 inline-block text-sm font-semibold text-primary">
                  Відкрити мої перевірки
                </Link>
              </div>
            </div>
          </Card>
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
  if (state.isPending) return <LoadingState />
  if (state.isError) return <ErrorState onRetry={onRetry} />
  const items = state.data?.items ?? []
  if (items.length === 0) {
    return <EmptyState title="Оцінених процедур поки немає" description="Стрічка з’явиться після публікації оцінок." />
  }
  return (
    <ol className="space-y-3">
      {items.map((tender) => (
        <li key={tender.id}>
          <Card className="space-y-3 p-4">
            <p className="text-xs text-muted-foreground">
              <span className="font-mono">{tender.code}</span> · {tender.buyer?.name ?? 'Замовник невідомий'}
            </p>
            <h3 className="break-words font-semibold leading-snug">
              <Link to={tenderDrawerHref(tender.id)} className="hover:text-primary">
                {tender.title ?? `Закупівля ${tender.cpv ?? tender.code}`}
              </Link>
            </h3>
            <ReferenceBadge tender={tender} stratified={stratified} />
          </Card>
        </li>
      ))}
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
  if (state.isPending) return <LoadingState />
  if (state.isError) return <ErrorState onRetry={onRetry} />
  const items = state.data?.items ?? []
  if (items.length === 0) {
    return <EmptyState title="Замовників поки немає" description="Список з’явиться після публікації оцінок." />
  }
  return (
    <ul className="space-y-3">
      {items.map((buyer) => (
        <li key={buyer.id}>
          <Link
            to={buyerPageHref(buyer.id)}
            className="block rounded-xl border border-border bg-card p-4 transition-colors hover:border-primary"
          >
            <p className="font-semibold">{buyer.name ?? 'Назва не вказана'}</p>
            <p className="font-mono text-xs text-muted-foreground">{buyer.id}</p>
            <p className="mt-3 text-sm">
              Згладжена частка верхнього 1%:{' '}
              <span className="font-semibold tabular-nums">
                {buyer.smoothed_top_share == null ? 'Немає даних' : formatPercent(buyer.smoothed_top_share)}
              </span>
            </p>
            <p className="text-xs text-muted-foreground">
              {formatCount(buyer.n_top_1pct)} з {formatCount(buyer.n_scored)} оцінених
            </p>
          </Link>
        </li>
      ))}
    </ul>
  )
}
