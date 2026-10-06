import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { Button } from '@/components/ui/button'
import { DatasetStamp } from '@/components/meta'
import { EmptyState, LoadingState } from '@/components/states'
import { formatPercent } from '@/features/tenders/format'
import { buyerPageHref } from '@/features/tenders/links'
import { formatCount, formatMoney } from '@/lib/format'
import { ListError } from './list-error'
import { LoadMore } from './load-more'
import {
  useBuyers,
  type BuyerListFilters,
  type BuyerPopulation,
} from './use-buyers'

const POPULATIONS: { value: BuyerPopulation; label: string }[] = [
  { value: 'scored', label: 'Скоровані' },
  { value: 'catalog', label: 'Весь каталог' },
]

// Пошук не відправляє запит на кожен символ: після паузи набору оновлюється адреса.
const SEARCH_DEBOUNCE_MS = 300
// Сервер відхиляє довший пошуковий рядок (read_contract.py), тож поле обмежує ввід так само.
const SEARCH_MAX_LENGTH = 200

const scoreFormat = new Intl.NumberFormat('uk-UA', { maximumFractionDigits: 3 })

/** Сторінка замовників: фільтри живуть в URL, сортування й пагінація — на сервері. */
export function BuyersPage() {
  const [params, setParams] = useSearchParams()
  const filters = parseFilters(params)
  const [draft, setDraft] = useState(filters.q)
  // Останнє значення, яке ми самі записали в адресу; зміна адреси ззовні — лише коли воно інше.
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

      <div className="flex flex-wrap items-center gap-3">
        <div role="group" aria-label="Сукупність" className="flex gap-2">
          {POPULATIONS.map((option) => (
            <Button
              key={option.value}
              type="button"
              variant="outline"
              aria-pressed={filters.population === option.value}
              onClick={() => {
                const next = draft.trim()
                setCommittedQ(next)
                setParams(
                  (current) =>
                    withFilters(current, { population: option.value, q: next }),
                  { replace: true },
                )
              }}
            >
              {option.label}
            </Button>
          ))}
        </div>
        <label className="flex flex-col text-sm">
          <span className="mb-1 text-muted-foreground">
            Пошук за назвою або ЄДРПОУ
          </span>
          <input
            type="search"
            maxLength={SEARCH_MAX_LENGTH}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            className="rounded-md border px-3 py-2"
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
        <EmptyState
          title="Немає замовників за цим запитом"
          description="Змініть сукупність або пошуковий запит."
        />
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
          <p className="text-sm text-muted-foreground">
            «Високий пріоритет» — верхній 1 % скорованих процедур за балом. Це
            відбір для перевірки, а не рейтинг ризику: великі портфелі мають
            перевагу за кількістю.
          </p>
          <div
            role="region"
            tabIndex={0}
            aria-label="Замовники"
            className="overflow-x-auto"
          >
            <table aria-label="Замовники" className="w-full text-sm">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th scope="col" className="py-2 pr-4">
                    Замовник
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Процедур у каталозі
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Скорованих
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Високий пріоритет
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Частка високого пріоритету
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Сума високого пріоритету
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Макс. бал
                  </th>
                </tr>
              </thead>
              <tbody>
                {list.items.map((buyer) => (
                  <tr key={buyer.id} className="border-t">
                    <td className="py-2 pr-4">
                      <Link
                        to={buyerPageHref(buyer.id)}
                        className="font-medium text-primary underline-offset-4 hover:underline"
                      >
                        {buyer.name ?? buyer.id}
                      </Link>
                    </td>
                    <td className="py-2 pr-4">
                      {formatCount(buyer.n_catalog)}
                    </td>
                    <td className="py-2 pr-4">{formatCount(buyer.n_scored)}</td>
                    <td className="py-2 pr-4">
                      {formatCount(buyer.n_top_1pct)}
                    </td>
                    <td className="py-2 pr-4">
                      {buyer.top_share === null
                        ? 'Немає даних'
                        : formatPercent(buyer.top_share)}
                    </td>
                    <td className="py-2 pr-4">
                      {buyer.top_amounts.length === 0
                        ? 'Немає даних'
                        : buyer.top_amounts
                            .map((money) => formatMoney(money))
                            .join(', ')}
                    </td>
                    <td className="py-2 pr-4">
                      {buyer.max_score === null
                        ? 'Немає даних'
                        : scoreFormat.format(Number(buyer.max_score))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <LoadMore
            visible={list.hasNextPage}
            count={list.items.length}
            busy={list.isFetchingNextPage}
            onClick={() => void list.fetchNextPage()}
          />
        </>
      )}
    </section>
  )
}

// Оновлює лише задані фільтри; решта параметрів адреси лишається як є.
function withFilters(
  current: URLSearchParams,
  next: Partial<BuyerListFilters>,
): URLSearchParams {
  const copy = new URLSearchParams(current)
  const merged = { ...parseFilters(current), ...next }
  copy.set('population', merged.population)
  if (merged.q) copy.set('q', merged.q)
  else copy.delete('q')
  return copy
}

function parseFilters(params: URLSearchParams): BuyerListFilters {
  const population =
    params.get('population') === 'catalog' ? 'catalog' : 'scored'
  return { population, q: (params.get('q') ?? '').trim() }
}
