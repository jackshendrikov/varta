import { Link, useSearchParams } from 'react-router'
import { LoadMore } from '@/components/cursor-load-more'
import { EmptyState, ErrorState, LoadingState } from '@/components/states'
import { ApiFailure } from '@/lib/api/errors'
import { formatDateTime } from '@/lib/format'
import { cn } from '@/lib/utils'
import { CASE_STATUSES, CASE_STATUS_LABELS } from './labels'
import { useCases, type CaseStatus } from './use-cases'
import { useDictionary } from '@/features/tenders/dictionary'
import { tenderSubline, tenderTitle } from '@/features/tenders/format'
import { DeleteCaseButton } from './delete-case-button'

/** Особиста черга перевірок; фільтр статусу живе в адресі, нотатки й чернетки ні. */
export function CasesPage() {
  const [params, setParams] = useSearchParams()
  const status = CASE_STATUSES.find((value) => value === params.get('status')) ?? null
  const list = useCases(status)
  const dictionary = useDictionary()

  function select(next: CaseStatus | null) {
    setParams(next ? { status: next } : {})
  }

  return (
    <div className="space-y-7">
      <div>
        <p className="eyebrow">Робота</p>
        <h1>Мої перевірки</h1>
        <p className="page-description">
          Процедури, які ви взяли в роботу. Список приватний: його бачите лише ви. Висновок означає вашу думку про
          сигнал, а не юридичне рішення.
        </p>
      </div>

      <div role="group" aria-label="Статус перевірки" className="flex flex-wrap gap-2">
        <FilterButton active={status === null} onClick={() => select(null)}>
          Усі
        </FilterButton>
        {CASE_STATUSES.map((value) => (
          <FilterButton key={value} active={status === value} onClick={() => select(value)}>
            {CASE_STATUS_LABELS[value]}
          </FilterButton>
        ))}
      </div>

      {list.isPending && <LoadingState />}
      {list.isError && list.items.length === 0 && (
        <ErrorState
          correlationId={list.error instanceof ApiFailure ? list.error.correlationId : null}
          onRetry={() => void list.refetch()}
        />
      )}
      {list.isSuccess && list.items.length === 0 && (
        <EmptyState
          title="Перевірок поки немає"
          description={
            status
              ? 'Немає перевірок із цим статусом.'
              : 'Відкрийте картку процедури й натисніть «Почати перевірку», щоб додати її сюди.'
          }
        >
          <Link to="/tenders" className="text-sm font-semibold text-primary">
            До процедур
          </Link>
        </EmptyState>
      )}

      {list.items.length > 0 && (
        <section aria-label="Список перевірок" className="space-y-3">
          {list.isError && (
            <p role="alert" className="text-sm text-attention">
              Не вдалося завантажити наступні записи.
            </p>
          )}
          <ul className="divide-y divide-border rounded-xl border border-border bg-card">
            {list.items.map((item) => {
              const tender = item.evidence_snapshot.artifact.tender
              return (
                <li key={item.id} className="grid gap-1 px-4 py-4 sm:px-5">
                  <Link to={`/cases/${item.id}`} className="break-words text-base font-semibold hover:underline">
                    {tenderTitle(tender)}
                  </Link>
                  <p className="text-xs text-muted-foreground">
                    {[...tenderSubline(tender, dictionary), CASE_STATUS_LABELS[item.status]].join(' · ')}
                    {item.note !== '' && ' · є нотатка'} · оновлено {formatDateTime(item.updated_at)}
                  </p>
                  <p className="text-sm text-muted-foreground">
                    {tender.buyer?.name ?? 'Замовник невідомий'}. Дані зафіксовано у публікації {item.dataset_id}.
                  </p>
                  <div className="mt-2 justify-self-start">
                    <DeleteCaseButton item={item} />
                  </div>
                </li>
              )
            })}
          </ul>
          <LoadMore
            visible={list.hasNextPage}
            busy={list.isFetchingNextPage}
            count={list.items.length}
            onClick={() => void list.fetchNextPage()}
          />
        </section>
      )}
    </div>
  )
}

function FilterButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: string }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        'min-h-11 rounded-md border border-border px-4 text-sm font-semibold',
        active ? 'bg-primary-soft text-primary' : 'text-muted-foreground hover:text-foreground',
      )}
    >
      {children}
    </button>
  )
}
