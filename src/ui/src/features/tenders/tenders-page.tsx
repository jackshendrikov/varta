import { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useVirtualizer } from '@tanstack/react-virtual'
import { useLocation, useNavigate, useSearchParams } from 'react-router'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { CoverageNotice, DatasetStamp } from '@/components/meta'
import {
  EmptyState,
  ErrorState,
  LoadingState,
  StorageUnavailableState,
  UnauthorizedState,
  UnpublishedState,
} from '@/components/states'
import { useAnalyticsDataset } from '@/features/analytics/use-stats'
import { ApiFailure, isDatasetUnpublished, isStorageUnavailable } from '@/lib/api/errors'
import { formatCount } from '@/lib/format'
import { cn } from '@/lib/utils'
import {
  applyTenderFilters,
  DEFAULT_PER_BUYER,
  PER_BUYER_OPTIONS,
  defaultTenderFilters,
  filtersKey,
  parseTenderFilters,
  toTenderQuery,
  type Population,
  type TenderFilters,
} from './filters'
import { SaveSearchForm } from '@/features/saved-searches/save-search-form'
import { TenderFilterForm } from './tender-filter-form'
import { TenderExportControl } from './tender-export-control'
import { isStratified } from './ranking'
import { TenderRow, type TenderSummary } from './tender-row'
import { TenderDrawer } from './tender-drawer'
import { useTenderFeed } from './use-tender-feed'

const ROW_ESTIMATE_PX = 176
const PREFETCH_ROWS = 20

export function TendersPage() {
  const [params, setParams] = useSearchParams()
  const location = useLocation()
  const navigate = useNavigate()
  const filters = useMemo(() => parseTenderFilters(params), [params])
  // Порядок за процентилем існує лише в публікації зі стратами, тому стрічка чекає на її метадані.
  const dataset = useAnalyticsDataset()
  const stratified = isStratified(dataset.data?.meta)
  const feed = useTenderFeed(filters, { stratified, enabled: !dataset.isPending })
  const queryClient = useQueryClient()
  const openerRef = useRef<HTMLElement | null>(null)
  const drawerId = params.get('tender')

  const pages = feed.data?.pages
  const rows = useMemo(() => pages?.flatMap((page) => page.items) ?? [], [pages])
  const meta = pages?.[0]?.meta ?? null
  const failure = feed.error instanceof ApiFailure ? feed.error : null
  // Статус 503 однаковий для відсутньої публікації й недоступного сховища, тож їх розрізняє код відповіді.
  const unpublished = isDatasetUnpublished(failure)
  const storageDown = isStorageUnavailable(failure)
  const requestedSort = toTenderQuery(filters, { cursor: null, datasetId: null }, stratified).sort
  const appliedSort = pages?.[0]?.sort_applied ?? requestedSort
  // Порядок за балом, якого користувач не обирав, треба назвати, інакше стрічка читається як процентильна.
  const scoreOrderImposed =
    filters.population === 'scored' && appliedSort === 'score_desc' && !(stratified && filters.sort === 'score_desc')

  const { hasNextPage, isFetchingNextPage, isFetchNextPageError, fetchNextPage } = feed
  // Після помилки наступної сторінки автозавантаження зупиняється, інакше ефект повторює запити без паузи.
  const loadMore = useCallback(() => {
    if (hasNextPage && !isFetchingNextPage && !isFetchNextPageError) void fetchNextPage()
  }, [hasNextPage, isFetchingNextPage, isFetchNextPageError, fetchNextPage])

  function applyFilters(next: TenderFilters) {
    setParams((current) => applyTenderFilters(current, next))
  }

  function setPopulation(population: Population) {
    applyFilters({
      ...filters,
      population,
      diversify: population === 'scored',
      perBuyer: '',
      sort: '',
      priorityBand: '',
      scoreMin: '',
    })
  }

  function openTender(id: string, trigger: HTMLElement) {
    openerRef.current = trigger
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        next.set('tender', id)
        return next
      },
      { state: { drawer: true } },
    )
  }

  // Картка, відкрита записом історії, закривається «назад», щоб не дублювати адресу.
  function closeTender() {
    if ((location.state as { drawer?: boolean } | null)?.drawer) {
      navigate(-1)
      return
    }
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        next.delete('tender')
        return next
      },
      { replace: true },
    )
  }

  function restoreOpenerFocus(event: Event) {
    event.preventDefault()
    const opener = openerRef.current
    if (opener?.isConnected) {
      opener.focus()
      return
    }
    // Без кнопки-ініціатора (пошук, посилання, дашборд) фокус іде до основного вмісту.
    document.getElementById('main')?.focus()
  }

  function resetFeed() {
    void queryClient.resetQueries({
      queryKey: ['tenders', 'feed', filtersKey(filters)],
    })
  }

  return (
    <div className="space-y-7">
      <div>
        <p className="eyebrow">Відбір</p>
        <h1>Процедури</h1>
        <p className="page-description">
          Закупівлі, які варто переглянути першими. Група пріоритету й позиція в групі схожих закупівель показують місце
          процедури серед подібних, а не доведене порушення.
        </p>
      </div>

      <section aria-label="Сукупність і пошук" className="space-y-4">
        <div className="flex flex-wrap items-center gap-3">
          <div
            role="group"
            aria-label="Сукупність процедур"
            className="inline-flex rounded-lg border border-border bg-card p-1"
          >
            <PopulationButton current={filters.population} value="scored" onSelect={setPopulation}>
              Оцінені
            </PopulationButton>
            <PopulationButton current={filters.population} value="catalog" onSelect={setPopulation}>
              Усі завершені, у гривнях
            </PopulationButton>
          </div>
          <p className="basis-full text-sm text-muted-foreground sm:basis-auto">
            {filters.population === 'scored'
              ? 'Лише процедури з модельною оцінкою пріоритету.'
              : 'Увесь каталог у гривнях. Процедури в інших валютах тут не показано; частина без ' +
                'балу позначена в рядках.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <label className="flex min-h-11 w-full items-center gap-3 sm:max-w-md">
            <span className="sr-only">Пошук за назвою, кодом або замовником</span>
            <SearchInput value={filters.q} onCommit={(q) => applyFilters({ ...filters, q })} />
          </label>
          {filters.population === 'scored' && (
            <>
              <label className="flex min-h-11 items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="size-4 accent-primary"
                  checked={filters.diversify}
                  onChange={(event) => applyFilters({ ...filters, diversify: event.target.checked })}
                />
                Обмежити кількість процедур від одного замовника
              </label>
              {filters.diversify && (
                <div className="flex min-h-11 items-center gap-2 text-sm">
                  <span>Не більше</span>
                  <Select
                    id="per-buyer"
                    aria-label="Найбільше процедур від одного замовника"
                    className="field w-20"
                    value={filters.perBuyer || DEFAULT_PER_BUYER}
                    onValueChange={(perBuyer) =>
                      applyFilters({ ...filters, perBuyer: perBuyer === DEFAULT_PER_BUYER ? '' : perBuyer })
                    }
                  >
                    {PER_BUYER_OPTIONS.map((count) => (
                      <option key={count} value={count}>
                        {count}
                      </option>
                    ))}
                  </Select>
                  <span>від замовника</span>
                </div>
              )}
              {stratified && (
                <div className="flex min-h-11 w-full items-center gap-2 text-sm sm:w-auto">
                  <span>Порядок</span>
                  <Select
                    id="sort"
                    aria-label="Порядок процедур"
                    className="field min-w-0 flex-1 sm:flex-none"
                    value={filters.sort}
                    onValueChange={(sort) => applyFilters({ ...filters, sort })}
                  >
                    <option value="">За позицією в групі схожих закупівель</option>
                    <option value="score_desc">За внутрішнім балом моделі</option>
                  </Select>
                </div>
              )}
            </>
          )}
        </div>
        {scoreOrderImposed && (
          <p className="text-sm text-muted-foreground">
            Порядок: за внутрішнім балом (позиція в групі схожих закупівель недоступна в цій публікації)
          </p>
        )}
      </section>

      <details className="rounded-xl border border-border bg-card p-5" open>
        <summary className="min-h-11 cursor-pointer text-sm font-semibold">Фільтри</summary>
        <div className="mt-5">
          <TenderFilterForm
            key={filtersKey(filters)}
            filters={filters}
            onApply={applyFilters}
            stratified={stratified}
          />
        </div>
      </details>

      <div className="flex flex-wrap items-center gap-3">
        <SaveSearchForm filters={filters} />
        <TenderExportControl
          key={filtersKey(filters)}
          filters={filters}
          stratified={stratified}
          datasetId={pages?.[0]?.dataset_id ?? null}
          disabled={rows.length === 0}
        />
      </div>

      {meta && <DatasetStamp meta={meta} />}
      {meta && <CoverageNotice coverage={meta.coverage} />}

      {failure?.status === 409 && (
        <div
          role="alert"
          className={
            'flex flex-wrap items-center gap-3 rounded-xl border border-attention/30 ' + 'bg-attention-soft p-4 text-sm'
          }
        >
          <p>Дані оновилися під час перегляду. Стрічку треба перечитати.</p>
          <Button variant="outline" onClick={resetFeed}>
            Оновити стрічку
          </Button>
        </div>
      )}
      {failure?.status === 422 && (
        <p role="alert" className="text-sm text-attention">
          Ця комбінація фільтрів не підтримується. Змініть фільтри і застосуйте знову.
        </p>
      )}

      {failure?.status === 429 && (
        <p role="alert" className="text-sm text-attention">
          Забагато запитів. Спробуйте через {failure.retryAfterSeconds ?? 'кілька'} с.
        </p>
      )}

      {feed.isPending && <LoadingState />}
      {!feed.isPending && failure?.status === 401 && <UnauthorizedState />}
      {!feed.isPending && unpublished && rows.length === 0 && <UnpublishedState subject="Список процедур" />}
      {!feed.isPending && storageDown && rows.length === 0 && (
        <StorageUnavailableState onRetry={() => void feed.refetch()} correlationId={failure?.correlationId ?? null} />
      )}
      {!feed.isPending && feed.isError && rows.length === 0 && failure?.status !== 401 && failure?.status !== 503 && (
        <ErrorState onRetry={() => void feed.refetch()} correlationId={failure?.correlationId ?? null} />
      )}

      {feed.isFetchNextPageError && rows.length > 0 && (
        <div
          role="alert"
          className={
            'flex flex-wrap items-center gap-3 rounded-xl border border-attention/30 ' + 'bg-attention-soft p-4 text-sm'
          }
        >
          <p>Не вдалося завантажити наступні процедури.</p>
          <Button variant="outline" onClick={() => void fetchNextPage()}>
            Спробувати знову
          </Button>
        </div>
      )}

      {!feed.isPending && feed.isSuccess && rows.length === 0 && (
        <EmptyState
          title="За цими умовами процедур немає"
          description="Спробуйте розширити період або прибрати частину умов."
        >
          <Button
            variant="outline"
            onClick={() =>
              applyFilters({
                ...defaultTenderFilters,
                population: filters.population,
              })
            }
          >
            Скинути фільтри
          </Button>
        </EmptyState>
      )}

      {rows.length > 0 && (
        <section aria-label="Результати" className="space-y-3">
          <p className="text-sm text-muted-foreground" aria-live="polite">
            Показано {formatCount(rows.length)} процедур
            {feed.hasNextPage ? ', прокрутіть список, щоб побачити ще' : ''}.
          </p>
          <VirtualFeed
            rows={rows}
            onOpen={openTender}
            hasMore={feed.hasNextPage}
            onNeedMore={loadMore}
            stratified={stratified}
          />
          {feed.hasNextPage && (
            <div className="flex justify-center">
              <Button variant="outline" onClick={loadMore} disabled={feed.isFetchingNextPage}>
                {feed.isFetchingNextPage ? 'Завантажуємо…' : 'Показати ще'}
              </Button>
            </div>
          )}
          {feed.isFetchingNextPage && (
            <span className="sr-only" role="status">
              Завантаження сторінки
            </span>
          )}
        </section>
      )}

      {drawerId && (
        <TenderDrawer key={drawerId} tenderId={drawerId} onClose={closeTender} onCloseAutoFocus={restoreOpenerFocus} />
      )}
    </div>
  )
}

function PopulationButton({
  current,
  value,
  onSelect,
  children,
}: {
  current: Population
  value: Population
  onSelect: (value: Population) => void
  children: string
}) {
  const active = current === value
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={() => onSelect(value)}
      className={cn(
        'min-h-11 rounded-md px-4 text-sm font-semibold',
        active ? 'bg-primary-soft text-primary' : 'text-muted-foreground hover:text-foreground',
      )}
    >
      {children}
    </button>
  )
}

/** Пошук фіксує значення в адресі з затримкою, щоб не створювати запис історії на кожен символ. */
function SearchInput({ value, onCommit }: { value: string; onCommit: (q: string) => void }) {
  const [text, setText] = useState(value)
  const [synced, setSynced] = useState(value)
  if (value !== synced) {
    setSynced(value)
    setText(value)
  }

  const commit = useEffectEvent((next: string) => onCommit(next))
  useEffect(() => {
    const trimmed = text.trim()
    if (trimmed === value) return
    const id = window.setTimeout(() => commit(trimmed), 250)
    return () => window.clearTimeout(id)
  }, [text, value])

  return (
    <input
      type="search"
      className="field"
      placeholder="Назва, код або замовник"
      maxLength={200}
      value={text}
      onChange={(event) => setText(event.target.value)}
      onKeyDown={(event) => {
        // Enter з незміненим текстом не додає запис історії з тією самою адресою.
        if (event.key === 'Enter' && text.trim() !== value) onCommit(text.trim())
      }}
    />
  )
}

function VirtualFeed({
  rows,
  onOpen,
  hasMore,
  onNeedMore,
  stratified,
}: {
  rows: TenderSummary[]
  onOpen: (id: string, trigger: HTMLElement) => void
  hasMore: boolean
  onNeedMore: () => void
  stratified: boolean
}) {
  const scrollRef = useRef<HTMLDivElement>(null)
  // TanStack Virtual не сумісний з автомемоізацією; пересчёт на кожному рендері очікуваний.
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_ESTIMATE_PX,
    overscan: 6,
    getItemKey: (index) => rows[index]?.id ?? index,
  })
  const items = virtualizer.getVirtualItems()
  const lastIndex = items.at(-1)?.index ?? -1

  useEffect(() => {
    if (hasMore && lastIndex >= rows.length - PREFETCH_ROWS) onNeedMore()
  }, [hasMore, lastIndex, rows.length, onNeedMore])

  return (
    <div
      ref={scrollRef}
      tabIndex={0}
      role="region"
      aria-label="Список процедур, прокручується"
      className={
        'max-h-[72vh] overflow-y-auto overscroll-contain rounded-xl border border-border ' +
        'bg-card focus-visible:outline-2 focus-visible:outline-offset-2 ' +
        'focus-visible:outline-primary'
      }
    >
      <ol className="relative m-0 list-none p-0" style={{ height: virtualizer.getTotalSize() }}>
        {items.map((item) => {
          const tender = rows[item.index]
          if (!tender) return null
          return (
            <li
              key={item.key}
              data-index={item.index}
              ref={virtualizer.measureElement}
              className="absolute left-0 top-0 w-full"
              style={{ transform: `translateY(${item.start}px)` }}
            >
              <TenderRow tender={tender} onOpen={onOpen} stratified={stratified} />
            </li>
          )
        })}
      </ol>
    </div>
  )
}
