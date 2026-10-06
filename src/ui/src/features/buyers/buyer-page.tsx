import { useQueryClient } from '@tanstack/react-query'
import { Link, useParams, useSearchParams } from 'react-router'
import { CoverageNotice, DatasetStamp } from '@/components/meta'
import { EmptyState, ErrorState, LoadingState } from '@/components/states'
import { ApiFailure } from '@/lib/api/errors'
import { formatCount, formatDate, formatMoney } from '@/lib/format'
import { formatPercent } from '@/features/tenders/format'
import { buyerFeedHref } from '@/features/tenders/links'
import { BuyerMonitorings } from './buyer-monitorings'
import { BuyerOverview } from './buyer-overview'
import { BuyerSeries } from './buyer-series'
import { BuyerSuppliers } from './buyer-suppliers'
import { isCpv, isRealDate } from './filter-values'
import { ProfileFilters, type PeriodBounds } from './profile-filters'
import { useBuyerProfile, type ProfileFilters as Filters } from './use-buyers'

const TABS = [
  { id: 'overview', label: 'Огляд' },
  { id: 'suppliers', label: 'Постачальники' },
  { id: 'series', label: 'Серії' },
  { id: 'monitorings', label: 'Моніторинги' },
] as const

type TabId = (typeof TABS)[number]['id']

/** Профіль замовника: вкладка і зріз зберігаються в URL, щоб повернення з процедури не губило контекст. */
export function BuyerPage() {
  const { id = '' } = useParams()
  const [params, setParams] = useSearchParams()
  const queryClient = useQueryClient()
  const tab = parseTab(params.get('tab'))
  const filters = parseFilters(params)
  const profile = useBuyerProfile(id, filters)

  function applyFilters(next: Filters) {
    setParams(
      (current) => {
        const copy = new URLSearchParams(current)
        setOrDelete(copy, 'from', next.dateFrom)
        setOrDelete(copy, 'to', next.dateTo)
        setOrDelete(copy, 'cpv', next.cpv)
        return copy
      },
      { replace: true },
    )
  }

  if (profile.isPending) return <LoadingState />

  if (profile.isError) {
    const failure = profile.error
    const correlationId =
      failure instanceof ApiFailure ? failure.correlationId : null
    if (failure instanceof ApiFailure && failure.status === 404) {
      return (
        <EmptyState
          title="Замовника не знайдено"
          description="Замовника не знайдено в поточних даних."
        />
      )
    }
    // Форма зрізу лишається на місці: з 422 користувач має змінити або скинути зріз.
    if (failure instanceof ApiFailure && failure.status === 422) {
      return (
        <section className="space-y-6">
          <ProfileFilters
            value={filters}
            bounds={null}
            onApply={applyFilters}
          />
          <EmptyState
            title="Зріз недоступний"
            description="Період поза опублікованими даними або CPV не відповідає формату. Змініть зріз або скиньте його."
          />
        </section>
      )
    }
    if (failure instanceof ApiFailure && failure.code === 'dataset_changed') {
      return (
        <ErrorState
          onRetry={() =>
            void queryClient.invalidateQueries({ queryKey: ['buyers'] })
          }
          correlationId={correlationId}
        />
      )
    }
    return (
      <ErrorState
        onRetry={() => void profile.refetch()}
        correlationId={correlationId}
      />
    )
  }

  const { data, meta } = profile.data
  const bounds: PeriodBounds = { from: meta.period.from, to: meta.period.to }
  const scoped = data.scope === 'filtered_catalog'
  const periodSet = filters.dateFrom !== null || filters.dateTo !== null
  const cpvSet = filters.cpv !== null
  // Без скорованих процедур посилання не веде на порожню стрічку, а на каталог з тим самим зрізом.
  const feedHref = buyerFeedHref(data.id, {
    population: data.n_scored === 0 ? 'catalog' : 'scored',
    cpv: filters.cpv,
    dateFrom: filters.dateFrom,
    dateTo: filters.dateTo,
  })

  return (
    <section className="space-y-6">
      <header className="space-y-3">
        <h1 className="text-2xl font-semibold">{data.name ?? data.id}</h1>
        <p className="text-sm text-muted-foreground">
          {scoped ? 'Обраний зріз' : 'Весь опублікований каталог, усі валюти'}
        </p>
        <DatasetStamp meta={meta} />
        <CoverageNotice coverage={data.coverage} />
      </header>

      <ul
        aria-label="Агрегати профілю"
        className="grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-3"
      >
        <li className="rounded-xl border p-3">
          <span className="block text-muted-foreground">
            Процедур у каталозі
          </span>
          <strong>{formatCount(data.n_catalog)}</strong>
        </li>
        <li className="rounded-xl border p-3">
          <span className="block text-muted-foreground">Скорованих</span>
          <strong>{formatCount(data.n_scored)}</strong>
        </li>
        <li className="rounded-xl border p-3">
          <span className="block text-muted-foreground">Високий пріоритет</span>
          <strong>{formatCount(data.n_top_1pct)}</strong>
        </li>
        <li className="rounded-xl border p-3">
          <span className="block text-muted-foreground">
            Частка високого пріоритету від скорованих
          </span>
          <strong>
            {data.top_share === null
              ? 'Немає даних'
              : formatPercent(data.top_share)}
          </strong>
          <span className="block text-xs text-muted-foreground">
            Відбір для перевірки, а не рейтинг ризику замовника.
          </span>
        </li>
        <li className="rounded-xl border p-3">
          <span className="block text-muted-foreground">
            Сума високого пріоритету
          </span>
          <strong>
            {data.top_amounts.length === 0
              ? 'Немає даних'
              : data.top_amounts.map((money) => formatMoney(money)).join(', ')}
          </strong>
        </li>
        <li className="rounded-xl border p-3">
          <span className="block text-muted-foreground">Період процедур</span>
          <strong>{formatDate(data.first_date)}</strong> –{' '}
          <strong>{formatDate(data.last_date)}</strong>
        </li>
        {(data.date_from || data.date_to) && (
          <li className="rounded-xl border p-3">
            <span className="block text-muted-foreground">
              Застосований період
            </span>
            <strong>{formatDate(data.date_from)}</strong> –{' '}
            <strong>{formatDate(data.date_to)}</strong>
          </li>
        )}
        {data.cpv && (
          <li className="rounded-xl border p-3">
            <span className="block text-muted-foreground">Зріз</span>
            <strong>CPV {data.cpv}</strong>
          </li>
        )}
      </ul>

      <ProfileFilters value={filters} bounds={bounds} onApply={applyFilters} />

      <nav aria-label="Розділи замовника">
        <ul className="flex flex-wrap gap-2">
          {TABS.map((item) => (
            <li key={item.id}>
              <Link
                to={tabHref(params, item.id)}
                aria-current={tab === item.id ? 'page' : undefined}
                className="rounded-md border px-3 py-1.5 text-sm aria-[current=page]:bg-primary-soft"
              >
                {item.label}
              </Link>
            </li>
          ))}
          <li>
            <Link
              to={feedHref}
              className="rounded-md border px-3 py-1.5 text-sm"
            >
              Процедури
            </Link>
          </li>
        </ul>
      </nav>

      {tab === 'series' && periodSet && (
        <p className="text-sm text-muted-foreground">
          Період сюди не застосовується: серії рахуються за датою фокусу.
        </p>
      )}
      {(tab === 'suppliers' || tab === 'monitorings') &&
        (periodSet || cpvSet) && (
          <p className="text-sm text-muted-foreground">
            Період і CPV сюди не застосовуються: вкладка показує весь каталог у
            UAH.
          </p>
        )}
      {tab === 'overview' && cpvSet && (
        <p className="text-sm text-muted-foreground">
          CPV сюди не застосовується: місячна активність і концентрація
          рахуються без CPV.
        </p>
      )}

      {tab === 'overview' && (
        <BuyerOverview
          buyerId={data.id}
          datasetId={meta.dataset_id}
          filters={filters}
        />
      )}
      {tab === 'suppliers' && (
        <BuyerSuppliers buyerId={data.id} datasetId={meta.dataset_id} />
      )}
      {tab === 'series' && (
        <BuyerSeries
          buyerId={data.id}
          datasetId={meta.dataset_id}
          cpv={filters.cpv}
          periodTo={meta.period.to}
        />
      )}
      {tab === 'monitorings' && (
        <BuyerMonitorings buyerId={data.id} datasetId={meta.dataset_id} />
      )}
    </section>
  )
}

function parseTab(value: string | null): TabId {
  return TABS.some((item) => item.id === value) ? (value as TabId) : 'overview'
}

// Некоректні значення з адреси відкидаються, а не передаються серверу.
function parseFilters(params: URLSearchParams): Filters {
  const from = params.get('from')
  const to = params.get('to')
  const cpv = params.get('cpv')
  return {
    dateFrom: from && isRealDate(from) ? from : null,
    dateTo: to && isRealDate(to) ? to : null,
    cpv: cpv && isCpv(cpv) ? cpv : null,
  }
}

function setOrDelete(
  params: URLSearchParams,
  key: string,
  value: string | null,
) {
  if (value) params.set(key, value)
  else params.delete(key)
}

// Перемикання вкладки зберігає зріз і вікно серій, тому фільтри не губляться.
function tabHref(params: URLSearchParams, tab: TabId): string {
  const copy = new URLSearchParams(params)
  copy.set('tab', tab)
  return `?${copy.toString()}`
}
