import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router'
import { ArrowUpRight, MapPin } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { LoadingState } from '@/components/states'
import { useDictionary } from '@/features/tenders/dictionary'
import { formatPercent } from '@/features/tenders/format'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import { formatCount, formatMoney } from '@/lib/format'
import type { components } from '@/lib/api/schema'
import type { StatsComparison } from './use-stats'
import shapes from './ukraine-regions.json'
import { StatsError } from './stats-error'

type RegionStats = components['schemas']['RegionStats']
type Metric = 'n_catalog' | 'n_top_1pct'

function normalizeRegion(name: string) {
  return name.toLocaleLowerCase('uk').replace(/область|обл\.|^м\.?\s*|місто|[\s’'ʼ.-]/gu, '')
}

export function RegionsSection({ datasetId, comparison }: { datasetId: string; comparison: StatsComparison }) {
  const [params, setParams] = useSearchParams()
  const [hovered, setHovered] = useState<string | null>(null)
  const [metric, setMetric] = useState<Metric>('n_catalog')
  const selected = shapes.find((shape) => shape.id === params.get('region'))
  const active = shapes.find((shape) => shape.id === hovered) ?? selected
  const dictionary = useDictionary()
  const query = useQuery({
    queryKey: ['analytics', 'regions', datasetId, comparison],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/v1/stats/regions', {
          params: { query: { dataset_id: datasetId, currency: 'UAH', comparison } },
        }),
      ),
  })
  const rows = query.data?.data ?? []
  function rowFor(name: string): RegionStats | undefined {
    return rows.find(
      (row) =>
        row.region !== null &&
        normalizeRegion(dictionary.regionName(row.region) ?? row.region) === normalizeRegion(name),
    )
  }
  const maximum = Math.max(1, ...shapes.map((shape) => rowFor(shape.name)?.[metric] ?? 0))
  const activeRow = active ? rowFor(active.name) : undefined
  const tenderParams = new URLSearchParams({ population: 'catalog', currency: 'UAH', region: activeRow?.region ?? '' })
  if (comparison === 'comparable') tenderParams.set('disclosure', 'mandatory')
  const unmatched = rows.filter((row) => !shapes.some((shape) => rowFor(shape.name) === row))
  const totalCount = rows.reduce((sum, row) => sum + row.n_catalog, 0)
  const unmappedCount = unmatched.reduce((sum, row) => sum + row.n_catalog, 0)
  const mappedCount = totalCount - unmappedCount
  const mappedShare = totalCount > 0 ? mappedCount / totalCount : null
  function select(id: string) {
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        if (id) next.set('region', id)
        else next.delete('region')
        return next
      },
      { replace: true },
    )
  }

  return (
    <section aria-labelledby="regions-title" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="regions-title" className="flex items-center gap-2 text-lg font-semibold">
          <MapPin aria-hidden="true" className="size-5 text-primary" />
          Закупівлі за регіонами
        </h2>
        <label className="flex items-center gap-2 text-sm">
          <span>Колір карти</span>
          <select className="field w-auto" value={metric} onChange={(event) => setMetric(event.target.value as Metric)}>
            <option value="n_catalog">Усього процедур</option>
            <option value="n_top_1pct">У верхньому 1%</option>
          </select>
        </label>
      </div>
      <p className="text-sm text-muted-foreground">
        Регіон визначено за адресою замовника. Наведіть на область або оберіть її, щоб переглянути числа. Київ показано
        окремо від Київської області.
      </p>
      {query.isPending && <LoadingState />}
      {query.isError && <StatsError error={query.error} onRetry={() => void query.refetch()} />}
      {query.isSuccess && (
        <>
          <div className="space-y-2 rounded-xl border border-border bg-muted/40 p-4">
            <p className="text-sm font-semibold">
              {mappedShare === null
                ? 'Немає процедур у вибраній сукупності'
                : `На карті: ${formatPercent(mappedShare)} процедур`}
            </p>
            {mappedShare !== null && (
              <div
                role="meter"
                aria-label="Покриття карти"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={mappedShare * 100}
                aria-valuetext={`${formatCount(mappedCount)} із ${formatCount(totalCount)} процедур`}
                className="h-2 overflow-hidden rounded-full bg-border"
              >
                <div className="h-full rounded-full bg-primary" style={{ width: `${mappedShare * 100}%` }} />
              </div>
            )}
            <p className="text-sm text-muted-foreground">
              Нанесено {formatCount(mappedCount)} із {formatCount(totalCount)} процедур вибраної сукупності.
              {unmappedCount > 0 && (
                <> Ще {formatCount(unmappedCount)} не нанесено: регіон не вказано або не вдалося розпізнати.</>
              )}
            </p>
            <p className="text-sm text-muted-foreground">
              Колір показує абсолютну кількість процедур за обраним показником, а не частку чи рівень ризику. Більші
              регіони можуть мати більше процедур через обсяг закупівель.
            </p>
          </div>
          <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_17rem]">
            <div className="min-w-0 rounded-xl bg-[#f6faf9] p-3">
              <svg
                viewBox="0 0 620 430"
                className="mx-auto block max-h-[28rem] w-full"
                role="group"
                aria-label="Інтерактивна карта України"
                onMouseLeave={() => setHovered(null)}
              >
                {shapes.map((shape) => {
                  const row = rowFor(shape.name)
                  const intensity = row ? Math.sqrt(row[metric] / maximum) : null
                  const highlighted = active?.id === shape.id
                  return (
                    <path
                      key={shape.id}
                      d={shape.path}
                      role={shape.id === '30' ? undefined : 'button'}
                      tabIndex={shape.id === '30' ? undefined : 0}
                      aria-hidden={shape.id === '30' ? true : undefined}
                      aria-label={shape.name}
                      aria-pressed={selected?.id === shape.id}
                      aria-describedby={active?.id === shape.id ? 'region-details' : undefined}
                      fill={
                        highlighted
                          ? '#08756c'
                          : intensity === null
                            ? '#e2e7ec'
                            : `hsl(168 40% ${90 - intensity * 50}%)`
                      }
                      stroke={highlighted ? '#17242d' : '#fff'}
                      strokeWidth={highlighted ? 2 : 1}
                      fillRule="evenodd"
                      className="cursor-pointer outline-none focus:stroke-[#17242d] focus:stroke-[3]"
                      onMouseEnter={() => setHovered(shape.id)}
                      onFocus={() => setHovered(shape.id)}
                      onBlur={() => setHovered(null)}
                      onClick={() => select(shape.id)}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter' || event.key === ' ') {
                          event.preventDefault()
                          select(shape.id)
                        }
                        if (event.key === 'Escape') {
                          setHovered(null)
                          select('')
                        }
                      }}
                    >
                      <title>
                        {shape.name}: {row ? `${formatCount(row[metric])} процедур` : 'Немає даних'}
                      </title>
                    </path>
                  )
                })}
                <circle
                  cx="281"
                  cy="110"
                  r="9"
                  role="button"
                  tabIndex={0}
                  aria-label="м. Київ"
                  aria-pressed={selected?.id === '30'}
                  aria-describedby={active?.id === '30' ? 'region-details' : undefined}
                  fill={active?.id === '30' ? '#08756c' : '#fff'}
                  stroke="#08756c"
                  strokeWidth="2"
                  className="cursor-pointer focus:stroke-[#17242d] focus:stroke-[3]"
                  onMouseEnter={() => setHovered('30')}
                  onFocus={() => setHovered('30')}
                  onBlur={() => setHovered(null)}
                  onClick={() => select('30')}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault()
                      select('30')
                    }
                    if (event.key === 'Escape') {
                      setHovered(null)
                      select('')
                    }
                  }}
                >
                  <title>м. Київ</title>
                </circle>
                <text x="295" y="114" className="pointer-events-none fill-foreground text-[11px] font-semibold">
                  Київ
                </text>
              </svg>
              <div className="flex flex-wrap items-center justify-between gap-2 px-2 text-xs text-muted-foreground">
                <span className="flex items-center gap-2">
                  Менше
                  <span className="h-2 w-24 rounded-full bg-gradient-to-r from-[#e5f4f0] to-[#3d8f7e]" />
                  Більше
                </span>
                <span className="flex items-center gap-2">
                  <span className="size-2.5 rounded-sm bg-border" />
                  Немає даних
                </span>
              </div>
            </div>
            <div
              id="region-details"
              className="min-h-64 space-y-4 rounded-xl border border-border p-4"
              aria-live="polite"
            >
              <label className="block space-y-2 text-sm">
                <span className="font-semibold">Регіон</span>
                <select
                  aria-label="Регіон на карті"
                  className="field"
                  value={selected?.id ?? ''}
                  onChange={(event) => select(event.target.value)}
                >
                  <option value="">Оберіть регіон</option>
                  {[...shapes]
                    .sort((a, b) => a.name.localeCompare(b.name, 'uk'))
                    .map((shape) => (
                      <option key={shape.id} value={shape.id}>
                        {shape.name}
                      </option>
                    ))}
                </select>
              </label>
              {active ? (
                <>
                  <h3 className="font-semibold">{active.name}</h3>
                  {activeRow ? (
                    <>
                      <dl className="space-y-3 text-sm">
                        <MetricRow label="Усього процедур" value={formatCount(activeRow.n_catalog)} />
                        <MetricRow label="Оцінено моделлю" value={formatCount(activeRow.n_scored)} />
                        <MetricRow label="У верхньому 1%" value={formatCount(activeRow.n_top_1pct)} />
                        <MetricRow
                          label="Частка серед оцінених"
                          value={
                            activeRow.n_scored
                              ? formatPercent(activeRow.n_top_1pct / activeRow.n_scored)
                              : 'Не визначена'
                          }
                        />
                        <MetricRow
                          label="Очікувана вартість"
                          value={
                            activeRow.amounts.length ? activeRow.amounts.map(formatMoney).join(', ') : 'Немає даних'
                          }
                        />
                      </dl>
                      <p className="text-xs text-muted-foreground">
                        Сума відома для {formatCount(activeRow.money_coverage.observed)} із{' '}
                        {formatCount(activeRow.n_catalog)} процедур.
                      </p>
                      <Button asChild variant="outline" className="w-full">
                        <Link to={`/tenders?${tenderParams.toString()}`}>
                          <ArrowUpRight aria-hidden="true" />
                          До процедур регіону
                        </Link>
                      </Button>
                    </>
                  ) : (
                    <p className="text-sm text-muted-foreground">
                      У цій сукупності даних для регіону немає. Це не означає відсутності закупівель.
                    </p>
                  )}
                </>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Наведіть на карту, натисніть на область або оберіть регіон зі списку. Вибір збережеться в адресі
                  сторінки.
                </p>
              )}
            </div>
          </div>
          <p className="text-xs text-muted-foreground">
            Межі:{' '}
            <a
              href="https://www.geoboundaries.org/api/current/gbOpen/UKR/ADM1/"
              target="_blank"
              rel="noreferrer"
              className="underline"
            >
              geoBoundaries
            </a>{' '}
            /{' '}
            <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer" className="underline">
              © OpenStreetMap contributors, ODbL
            </a>
            .
          </p>
        </>
      )}
    </section>
  )
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-wrap justify-between gap-x-3 gap-y-1">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  )
}
