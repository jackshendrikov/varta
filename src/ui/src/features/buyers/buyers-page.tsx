import { useEffect, useId, useState } from 'react'
import { ChevronDown, ChevronUp, Search } from 'lucide-react'
import { Link, useSearchParams } from 'react-router'
import { Button } from '@/components/ui/button'
import { DatasetStamp } from '@/components/meta'
import { EmptyState, LoadingState } from '@/components/states'
import { formatPercent } from '@/features/tenders/format'
import { buyerPageHref } from '@/features/tenders/links'
import { formatCount, formatMoney } from '@/lib/format'
import { cn } from '@/lib/utils'
import { ListError } from './list-error'
import { LoadMore } from '@/components/cursor-load-more'
import { useBuyers, type BuyerListFilters, type BuyerPopulation } from './use-buyers'

const POPULATIONS: { value: BuyerPopulation; label: string }[] = [
  { value: 'scored', label: 'Оцінені моделлю' },
  { value: 'catalog', label: 'Весь каталог' },
]

// Пошук не відправляє запит на кожен символ: після паузи набору оновлюється адреса.
const SEARCH_DEBOUNCE_MS = 300
// Сервер відхиляє довший пошуковий рядок (read_contract.py), тож поле обмежує ввід так само.
const SEARCH_MAX_LENGTH = 200

/** Сторінка замовників: фільтри живуть в URL, сортування й пагінація виконуються на сервері. */
export function BuyersPage() {
  const [params, setParams] = useSearchParams()
  const filters = parseFilters(params)
  const [draft, setDraft] = useState(filters.q)
  const [compactNames, setCompactNames] = useState(true)
  // Останнє значення, яке ми самі записали в адресу; зміна адреси ззовні враховується лише коли воно інше.
  const [committedQ, setCommittedQ] = useState(filters.q)
  const list = useBuyers(filters)
  const meta = list.firstPage?.meta

  if (filters.q !== committedQ) {
    setCommittedQ(filters.q)
    setDraft(filters.q)
  }

  useEffect(() => {
    const next = draft.trim()
    if (next === committedQ) return
    const timer = window.setTimeout(() => {
      setCommittedQ(next)
      setParams((current) => withFilters(current, { q: next }), {
        replace: true,
      })
    }, SEARCH_DEBOUNCE_MS)
    return () => window.clearTimeout(timer)
  }, [draft, committedQ, setParams])

  return (
    <section className="space-y-6">
      <header className="space-y-2">
        <h1 className="text-2xl font-semibold">Замовники</h1>
        {meta && <DatasetStamp meta={meta} />}
      </header>

      <div className="flex flex-wrap items-end gap-4 rounded-xl border border-border bg-card p-4">
        <div role="group" aria-label="Сукупність" className="inline-flex min-h-11 rounded-lg bg-muted p-1">
          {POPULATIONS.map((option) => (
            <Button
              key={option.value}
              type="button"
              variant="ghost"
              className={
                filters.population === option.value
                  ? 'min-h-9 bg-card text-primary shadow-sm'
                  : 'min-h-9 text-muted-foreground'
              }
              aria-pressed={filters.population === option.value}
              onClick={() => {
                const next = draft.trim()
                setCommittedQ(next)
                setParams((current) => withFilters(current, { population: option.value, q: next }), { replace: true })
              }}
            >
              {option.label}
            </Button>
          ))}
        </div>
        <label className="relative w-full text-sm sm:max-w-md sm:flex-1">
          <span className="sr-only">Пошук за назвою або ЄДРПОУ</span>
          <Search
            aria-hidden="true"
            className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
          />
          <input
            type="search"
            maxLength={SEARCH_MAX_LENGTH}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            className="field pl-10"
            placeholder="Назва організації або ЄДРПОУ"
          />
        </label>
      </div>

      {list.isPending && <LoadingState />}

      {list.isError && list.items.length === 0 && (
        <ListError
          error={list.error}
          datasetChanged={list.datasetChanged}
          onRetry={() => void list.refetch()}
          onRestart={list.restart}
        />
      )}

      {list.isSuccess && list.items.length === 0 && (
        <EmptyState title="Немає замовників за цим запитом" description="Змініть сукупність або пошуковий запит." />
      )}

      {list.items.length > 0 && (
        <>
          {list.isError && (
            <ListError
              error={list.error}
              datasetChanged={list.datasetChanged}
              onRetry={() => void list.refetch()}
              onRestart={list.restart}
            />
          )}
          <div className="flex flex-col items-start justify-between gap-4 px-[18px] xl:flex-row">
            <div className="min-w-0 flex-1 space-y-1 text-sm leading-6 text-muted-foreground">
              <p>
                Замовники впорядковані за часткою закупівель у верхньому 1% з урахуванням обсягу. Це черга для
                перевірки, а не рейтинг ризику.
              </p>
              <details>
                <summary className="min-h-9 cursor-pointer py-1 font-medium text-primary">Як формується черга</summary>
                <p className="max-w-3xl pb-2">
                  Вгорі замовники, у яких найбільша частка оцінених закупівель потрапила до верхнього 1% серед схожих за
                  сумою. Якщо закупівель мало, частку наближено до звичайного рівня 1%, щоб кілька випадкових збігів не
                  піднімали замовника нагору; фактична частка показана поруч.
                </p>
              </details>
            </div>
            <div role="group" aria-label="Вигляд назв" className="inline-flex rounded-lg bg-muted p-1">
              {[true, false].map((compact) => (
                <Button
                  key={String(compact)}
                  variant="ghost"
                  aria-pressed={compactNames === compact}
                  className={compactNames === compact ? 'bg-card text-primary shadow-sm' : 'text-muted-foreground'}
                  onClick={() => setCompactNames(compact)}
                >
                  {compact ? 'Короткі назви' : 'Повні назви'}
                </Button>
              ))}
            </div>
          </div>
          <div role="region" tabIndex={0} aria-label="Замовники" className="overflow-x-auto">
            <table aria-label="Замовники" className="buyers-table data-table w-full min-w-[1080px] text-sm">
              <colgroup>
                {[30, 10, 10, 15, 11, 10, 14].map((width, index) => (
                  <col key={index} style={{ width: `${width}%` }} />
                ))}
              </colgroup>
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th scope="col" className="py-2 pr-4">
                    Замовник
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Усього <br />
                    закупівель
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Оцінено <br />
                    моделлю
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Частка з урахуванням <br />
                    обсягу
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    <span className="whitespace-nowrap">У верхньому</span> <br />
                    <span className="whitespace-nowrap">1%</span>
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Фактична <br />
                    частка
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Сума у <br />
                    <span className="whitespace-nowrap">верхньому 1%</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {list.items.map((buyer) => (
                  <tr key={buyer.id} className="border-t">
                    <td className="py-2 pr-4">
                      <BuyerName name={buyer.name ?? buyer.id} id={buyer.id} compact={compactNames} />
                      <p className="mt-1 text-xs text-muted-foreground">ЄДРПОУ {buyer.id}</p>
                    </td>
                    <td className="numeric-cell">{formatCount(buyer.n_catalog)}</td>
                    <td className="numeric-cell">{formatCount(buyer.n_scored)}</td>
                    <td className="numeric-cell font-semibold">
                      {buyer.smoothed_top_share == null ? 'Замало закупівель' : formatPercent(buyer.smoothed_top_share)}
                    </td>
                    <td className="numeric-cell">{formatCount(buyer.n_top_1pct)}</td>
                    <td className="numeric-cell">
                      {buyer.top_share === null ? 'Немає даних' : formatPercent(buyer.top_share)}
                    </td>
                    <td className="numeric-cell">
                      {buyer.top_amounts.length === 0
                        ? 'Немає даних'
                        : buyer.top_amounts.map((money) => formatMoney(money)).join(', ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex justify-center">
            <LoadMore
              visible={list.hasNextPage}
              count={list.items.length}
              busy={list.isFetchingNextPage}
              onClick={() => void list.fetchNextPage()}
            />
          </div>
        </>
      )}
    </section>
  )
}

function BuyerName({ name, id, compact }: { name: string; id: string; compact: boolean }) {
  const nameId = useId()
  const [expanded, setExpanded] = useState(false)
  const collapsible = compact && name.length > 70
  const collapsed = collapsible && !expanded
  return (
    <div className="space-y-1">
      <Link
        id={nameId}
        to={buyerPageHref(id)}
        className={cn('block font-medium text-primary underline-offset-4 hover:underline', collapsed && 'line-clamp-2')}
      >
        {name}
      </Link>
      {collapsible && (
        <button
          type="button"
          aria-expanded={expanded}
          aria-controls={nameId}
          className={cn(
            'inline-flex min-h-11 items-center gap-1 text-xs font-medium md:min-h-9',
            'text-muted-foreground hover:text-primary',
          )}
          onClick={() => setExpanded((current) => !current)}
        >
          {expanded ? (
            <ChevronUp aria-hidden="true" className="size-3.5" />
          ) : (
            <ChevronDown aria-hidden="true" className="size-3.5" />
          )}
          {expanded ? 'Згорнути назву' : 'Показати повну назву'}
        </button>
      )}
    </div>
  )
}

// Оновлює лише задані фільтри; решта параметрів адреси лишається як є.
function withFilters(current: URLSearchParams, next: Partial<BuyerListFilters>): URLSearchParams {
  const copy = new URLSearchParams(current)
  const merged = { ...parseFilters(current), ...next }
  copy.set('population', merged.population)
  if (merged.q) copy.set('q', merged.q)
  else copy.delete('q')
  return copy
}

function parseFilters(params: URLSearchParams): BuyerListFilters {
  const population = params.get('population') === 'catalog' ? 'catalog' : 'scored'
  return { population, q: (params.get('q') ?? '').trim() }
}
