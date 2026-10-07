import { useEffect, useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'
import { LoadMore } from '@/components/cursor-load-more'
import { Field } from '@/components/form-field'
import { EmptyState, ErrorState, LoadingState } from '@/components/states'
import { Button } from '@/components/ui/button'
import { currentUserQuery } from '@/features/auth/session'
import { discardDraft, draftKey, useDraft } from '@/features/cases/draft-store'
import { ApiFailure, isRevisionConflict } from '@/lib/api/errors'
import { formatDateTime } from '@/lib/format'
import { SEARCH_NAME_MAX_LENGTH, describeSaved, savedToSearch } from './saved-filters'
import { useDeleteSavedSearch, useRenameSavedSearch, useSavedSearches, type SavedSearch } from './use-saved-searches'

/** Власні збережені запити: відкрити в стрічці, перейменувати, видалити. */
export function SavedSearchesPage() {
  const list = useSavedSearches()

  return (
    <div className="space-y-7">
      <div>
        <p className="eyebrow">Робота</p>
        <h1>Збережені запити</h1>
        <p className="page-description">
          Набори фільтрів стрічки процедур. Вони приватні й зберігають лише умови відбору, а не результати: після
          оновлення даних той самий запит може показати інші процедури.
        </p>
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
          title="Збережених запитів немає"
          description="Задайте фільтри в стрічці процедур і натисніть «Зберегти запит»."
        >
          <Link to="/tenders" className="text-sm font-semibold text-primary">
            До процедур
          </Link>
        </EmptyState>
      )}

      {list.items.length > 0 && (
        <section aria-label="Список збережених запитів" className="space-y-3">
          {list.isError && (
            <p role="alert" className="text-sm text-attention">
              Не вдалося завантажити наступні записи.
            </p>
          )}
          <ul className="divide-y divide-border rounded-xl border border-border bg-card">
            {list.items.map((item) => (
              <SearchRow key={item.id} item={item} />
            ))}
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

/** Рядок збереженого запиту; чернетка нової назви лише в пам'яті й несе ревізію, від якої почалась. */
type RenameDraft = { name: string; baseRevision: number }

function SearchRow({ item }: { item: SavedSearch }) {
  const me = useQuery(currentUserQuery)
  if (!me.data) return null
  return <Row item={item} userId={me.data.id} />
}

function Row({ item, userId }: { item: SavedSearch; userId: string }) {
  const key = draftKey(userId, 'search-name', item.id)
  const { draft, setDraft } = useDraft<RenameDraft>(key)
  const [local, setLocal] = useState<'view' | 'rename' | 'delete'>('view')
  const [error, setError] = useState<string | null>(null)
  const rename = useRenameSavedSearch(key)
  const remove = useDeleteSavedSearch()
  const busy = rename.isPending || remove.isPending
  // Чернетка в пам'яті повертає форму перейменування після навігації чи повторного входу.
  const mode = draft !== undefined && local === 'view' ? 'rename' : local
  const name = draft?.name ?? item.name
  const conflict = isRevisionConflict(rename.error)

  // Після конфлікту й перечитування чернетка переходить на актуальну ревізію: текст лишається, повтор свідомий.
  useEffect(() => {
    if (conflict && draft && draft.baseRevision !== item.revision) {
      setDraft({ ...draft, baseRevision: item.revision })
    }
  }, [conflict, draft, item.revision, setDraft])

  function submitRename(event: FormEvent) {
    event.preventDefault()
    const trimmed = name.trim()
    if (busy) return
    // Без правок нічого надсилати: форму просто закриваємо.
    if (!draft) {
      setLocal('view')
      return
    }
    if (trimmed === '') {
      setError('Вкажіть назву запиту.')
      return
    }
    setError(null)
    rename.mutate(
      { input: { id: item.id, name: trimmed, expectedRevision: draft.baseRevision }, submitted: draft },
      {
        onSuccess: () => setLocal('view'),
        onError: (failure) => setError(describeFailure(failure)),
      },
    )
  }

  function confirmDelete() {
    if (busy) return
    setError(null)
    remove.mutate(
      { id: item.id, revision: item.revision },
      { onError: (failure) => setError(describeFailure(failure)) },
    )
  }

  return (
    <li className="grid gap-3 px-4 py-4 sm:px-5">
      {mode === 'rename' ? (
        <form onSubmit={submitRename} noValidate>
          <fieldset disabled={rename.isPending} className="m-0 min-w-0 space-y-3 border-0 p-0">
            <Field id={`search-name-${item.id}`} label="Назва запиту" error={error ?? undefined}>
              <input
                id={`search-name-${item.id}`}
                className="field"
                maxLength={SEARCH_NAME_MAX_LENGTH}
                value={name}
                onChange={(event) =>
                  setDraft(
                    { name: event.target.value, baseRevision: draft?.baseRevision ?? item.revision },
                    event.target.value.trim() !== item.name,
                  )
                }
              />
            </Field>
            <div className="flex gap-2">
              <Button type="submit" disabled={busy}>
                {rename.isPending ? 'Зберігаємо…' : 'Зберегти назву'}
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  discardDraft(key)
                  setLocal('view')
                  setError(null)
                }}
              >
                Скасувати
              </Button>
            </div>
          </fieldset>
        </form>
      ) : (
        <>
          <div>
            <h2 className="break-words text-base font-semibold">{item.name}</h2>
            <p className="text-sm text-muted-foreground">{describeSaved(item.filters)}</p>
            <p className="text-xs text-muted-foreground">Оновлено {formatDateTime(item.updated_at)}</p>
          </div>
          {error && (
            <p role="alert" className="text-sm text-attention">
              {error}
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <Button asChild>
              <Link to={`/tenders?${savedToSearch(item.filters)}`} aria-label={`Відкрити запит ${item.name} у стрічці`}>
                Відкрити в стрічці
              </Link>
            </Button>
            <Button
              variant="outline"
              aria-label={`Перейменувати запит ${item.name}`}
              onClick={() => {
                setLocal('rename')
                setError(null)
              }}
            >
              Перейменувати
            </Button>
            {mode === 'delete' ? (
              <>
                <Button variant="outline" disabled={busy} onClick={confirmDelete}>
                  {remove.isPending ? 'Видаляємо…' : `Підтвердити видалення ${item.name}`}
                </Button>
                <Button variant="ghost" onClick={() => setLocal('view')}>
                  Не видаляти
                </Button>
              </>
            ) : (
              <Button variant="ghost" aria-label={`Видалити запит ${item.name}`} onClick={() => setLocal('delete')}>
                Видалити
              </Button>
            )}
          </div>
        </>
      )}
    </li>
  )
}

function describeFailure(error: unknown): string {
  if (isRevisionConflict(error)) {
    return 'Запит змінено в іншій вкладці. Список оновлено; перегляньте актуальну назву й повторіть дію.'
  }
  if (error instanceof ApiFailure) {
    if (error.status === 404) return 'Запиту вже немає. Список оновлено.'
    if (error.status === 422) return 'Сервер відхилив назву. Перевірте її довжину.'
    if (error.status === 429) return `Забагато запитів. Спробуйте через ${error.retryAfterSeconds ?? 'кілька'} с.`
  }
  return 'Не вдалося виконати дію. Спробуйте ще раз.'
}
