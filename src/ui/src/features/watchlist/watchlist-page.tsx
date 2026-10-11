import { Link, useSearchParams } from 'react-router'
import { DatasetStamp } from '@/components/meta'
import { LoadMore } from '@/components/cursor-load-more'
import { EmptyState, LoadingState, UnpublishedState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { ListError } from '@/features/buyers/list-error'
import { useDictionary, type Dictionary } from '@/features/tenders/dictionary'
import { buyerPageHref, tenderPageHref } from '@/features/tenders/links'
import type { components } from '@/lib/api/schema'
import { formatCount, formatDate, formatMoney } from '@/lib/format'
import { defaultWatchlistFilters, parseWatchlistFilters, watchlistSearch, type WatchlistFilters } from './filters'
import { LevelBadge, RuleCodeBadge, RuleList, UnknownRules } from './indicator-badges'
import { LEVELS, RULES, RULE_CODES, plural, unknownRules } from './rules'
import { isWatchlistUnpublished, useWatchlist } from './use-watchlist'
import { WatchlistFilterForm } from './watchlist-filter-form'

type WatchlistItem = components['schemas']['WatchlistItem']

/** Черга процедур поза областю моделі, впорядкована предметними індикаторами; фільтри живуть в адресі. */
export function WatchlistPage() {
  const [params, setParams] = useSearchParams()
  const filters = parseWatchlistFilters(params)
  const list = useWatchlist(filters)
  const meta = list.firstPage?.meta
  const unpublished = isWatchlistUnpublished(list.error)
  const search = watchlistSearch(filters).toString()
  const filtered = search !== ''

  function apply(next: WatchlistFilters) {
    setParams(watchlistSearch(next), { replace: true })
  }

  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <h1>Черга за індикаторами</h1>
        <p className="page-description">
          Тут зібрано процедури поза областю моделі, для яких бала немає, насамперед закупівлі на 50-99,55 тис. грн з
          обов’язковим оприлюдненням. Їх упорядковують предметні індикатори: правила про суму біля порога, серії
          закупівель, концентрацію витрат замовника й повторні договори з тим самим постачальником. Правило описує
          процедуру й саме по собі не доводить порушення.
        </p>
        {meta && <DatasetStamp meta={meta} />}
      </header>

      <Legend />

      <section aria-label="Фільтри черги" className="rounded-xl border border-border bg-card p-4 sm:p-5">
        <WatchlistFilterForm key={search} filters={filters} onApply={apply} />
      </section>

      {list.isPending && <LoadingState />}

      {!list.isPending && unpublished && <UnpublishedState subject="Черга за індикаторами" />}

      {list.isError && !unpublished && list.items.length === 0 && (
        <ListError
          error={list.error}
          datasetChanged={list.datasetChanged}
          onRetry={() => void list.refetch()}
          onRestart={list.restart}
        />
      )}

      {list.isSuccess && list.items.length === 0 && (
        <EmptyState
          title={filtered ? 'За цими умовами процедур немає' : 'У типовому списку поки немає процедур'}
          description={
            filtered
              ? 'Змініть або скиньте фільтри. Рівень I-3 показується лише тоді, коли його обрано у фільтрі.'
              : 'У типовому списку немає процедур рівнів I-1 та I-2. ' +
                'Оберіть рівень I-3 у фільтрі, щоб переглянути інші спрацювання.'
          }
        >
          {filtered && (
            <Button variant="outline" onClick={() => apply(defaultWatchlistFilters)}>
              Скинути фільтри
            </Button>
          )}
        </EmptyState>
      )}

      {list.items.length > 0 && (
        <section aria-labelledby="watchlist-results" className="space-y-3">
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <h2 id="watchlist-results" className="text-lg font-semibold">
              Процедури в черзі
            </h2>
            <p className="text-sm text-muted-foreground" aria-live="polite">
              Показано {formatCount(list.items.length)}{' '}
              {plural(list.items.length, 'процедуру', 'процедури', 'процедур')}
            </p>
          </div>
          {list.isError && (
            <ListError
              error={list.error}
              datasetChanged={list.datasetChanged}
              onRetry={() => void list.fetchNextPage()}
              onRestart={list.restart}
            />
          )}
          <ol className="overflow-hidden rounded-xl border border-border bg-card">
            {list.items.map((item) => (
              <WatchlistRow key={item.tender_id} item={item} />
            ))}
          </ol>
          <div className="flex justify-center">
            <LoadMore
              visible={list.hasNextPage}
              count={list.items.length}
              busy={list.isFetchingNextPage}
              onClick={() => void list.fetchNextPage()}
            />
          </div>
        </section>
      )}
    </div>
  )
}

/** Розшифровка правил і рівнів; згорнута, щоб не повторювати пояснення в кожному рядку. */
function Legend() {
  return (
    <details className="group rounded-xl border border-border bg-card px-4 sm:px-5">
      <summary className="flex min-h-11 cursor-pointer items-center py-2 text-sm font-semibold text-primary">
        Як читати правила й рівні
      </summary>
      <div className="grid gap-6 pb-5 pt-2 text-sm leading-6 lg:grid-cols-2">
        <section aria-labelledby="legend-rules" className="space-y-3">
          <h2 id="legend-rules" className="text-base font-semibold">
            Правила
          </h2>
          <ul className="space-y-3">
            {RULE_CODES.map((code) => (
              <li key={code} className="flex items-start gap-2.5">
                <RuleCodeBadge code={code} />
                <p className="min-w-0">
                  <span className="font-semibold">{RULES[code].name}.</span>{' '}
                  <span className="text-muted-foreground">{RULES[code].definition}</span>
                </p>
              </li>
            ))}
          </ul>
          <p className="text-muted-foreground">
            I1 та I2 називаємо правилами порога, I3 та I4 правилами постачальників. Якщо даних для правила бракує, його
            стан невідомий, а не «не спрацювало».
          </p>
        </section>
        <section aria-labelledby="legend-levels" className="space-y-3">
          <h2 id="legend-levels" className="text-base font-semibold">
            Рівні й порядок
          </h2>
          <ul className="space-y-3">
            {([1, 2, 3] as const).map((level) => (
              <li key={level} className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <LevelBadge level={level} />
                <span>{LEVELS[level].meaning}</span>
              </li>
            ))}
          </ul>
          <p className="text-muted-foreground">
            Типовий список містить рівні I-1 та I-2 і не більше трьох процедур одного відомого замовника. Рівень I-3
            відкривається фільтром. У межах рівня вище стоять процедури, де спрацювало більше правил, далі новіші. Ваг у
            правил немає: рівень не є балом, ймовірністю чи оцінкою ризику.
          </p>
        </section>
      </div>
    </details>
  )
}

function cpvLabel(cpv2: string | null, dictionary: Dictionary): string | null {
  if (!cpv2) return null
  const name = dictionary.cpvDivisionName(cpv2)
  return name ? `${name} (CPV ${cpv2})` : `Розділ CPV ${cpv2}`
}

function WatchlistRow({ item }: { item: WatchlistItem }) {
  const dictionary = useDictionary()
  const region = dictionary.regionName(item.region)
  const subline = [cpvLabel(item.cpv2, dictionary), formatDate(item.regime_date), region].filter(Boolean).join(' · ')
  return (
    <li className="border-b border-border last:border-b-0">
      <article className="grid gap-4 px-4 py-5 sm:grid-cols-[minmax(0,1fr)_auto] sm:px-5">
        <div className="min-w-0 space-y-1.5">
          <p className="text-xs text-muted-foreground">{subline}</p>
          <h3 className="break-words text-base font-semibold leading-snug">
            <Link to={tenderPageHref(item.tender_id)} className="hover:underline">
              {item.tender_code ?? 'Процедура без публічного коду'}
            </Link>
          </h3>
          <p className="text-sm text-muted-foreground">
            {item.buyer ? (
              <Link to={buyerPageHref(item.buyer.id)} className="hover:text-primary hover:underline">
                {item.buyer.name ?? 'Назва замовника не вказана'}{' '}
                <span className="whitespace-nowrap text-xs">(ЄДРПОУ {item.buyer.id})</span>
              </Link>
            ) : (
              'Замовник невідомий'
            )}
          </p>
          <div className="space-y-2 pt-2">
            <RuleList rules={item.rules} />
            <UnknownRules codes={unknownRules(item.rule_states)} />
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3 sm:flex-col sm:items-end sm:text-right">
          <p className="text-base font-semibold tabular-nums">{formatMoney(item.amount)}</p>
          <LevelBadge level={item.level} />
        </div>
      </article>
    </li>
  )
}
