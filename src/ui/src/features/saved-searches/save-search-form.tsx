import { useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Bookmark } from 'lucide-react'
import { Link } from 'react-router'
import { Field } from '@/components/form-field'
import { Button } from '@/components/ui/button'
import { currentUserQuery } from '@/features/auth/session'
import { discardDraft, draftKey, useDraft } from '@/features/cases/draft-store'
import type { TenderFilters } from '@/features/tenders/filters'
import { ApiFailure } from '@/lib/api/errors'
import { SEARCH_NAME_MAX_LENGTH, filtersToSaved } from './saved-filters'
import { useCreateSavedSearch } from './use-saved-searches'

type NameDraft = { name: string }

/** Збереження поточних фільтрів стрічки; успіх показується лише після відповіді сервера. */
export function SaveSearchForm({ filters }: { filters: TenderFilters }) {
  const me = useQuery(currentUserQuery)
  if (!me.data) return null
  return <Form userId={me.data.id} filters={filters} />
}

function Form({ userId, filters }: { userId: string; filters: TenderFilters }) {
  const key = draftKey(userId, 'search-new', 'form')
  const { draft, setDraft } = useDraft<NameDraft>(key)
  const [opened, setOpened] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const create = useCreateSavedSearch(key)
  // Чернетка в пам'яті повертає форму відкритою після навігації чи повторного входу.
  const open = opened || draft !== undefined
  const name = draft?.name ?? ''

  function submit(event: FormEvent) {
    event.preventDefault()
    if (create.isPending) return
    const trimmed = name.trim()
    if (trimmed === '' || !draft) {
      setError('Вкажіть назву запиту.')
      return
    }
    setError(null)
    create.mutate(
      { input: { name: trimmed, filters: filtersToSaved(filters) }, submitted: draft },
      {
        onSuccess: () => setOpened(false),
        onError: (failure) => setError(describeFailure(failure)),
      },
    )
  }

  if (!open) {
    return (
      <div className="contents">
        <Button
          variant="outline"
          onClick={() => {
            create.reset()
            setOpened(true)
          }}
        >
          <Bookmark aria-hidden="true" />
          Зберегти запит
        </Button>
        {create.isSuccess && (
          <p role="status" className="basis-full text-sm text-primary">
            Запит збережено на сервері.{' '}
            <Link to="/saved-searches" className="font-semibold underline-offset-4 hover:underline">
              Мої запити
            </Link>
          </p>
        )}
      </div>
    )
  }

  return (
    <form onSubmit={submit} noValidate className="w-full max-w-md">
      {/* Під час запиту поле заблоковане: набраний за цей час текст інакше зникав би після відповіді. */}
      <fieldset disabled={create.isPending} className="m-0 min-w-0 space-y-3 border-0 p-0">
        <Field
          id="save-search-name"
          label="Назва запиту"
          hint="Зберігаються лише поточні фільтри, а не результати."
          error={error ?? undefined}
        >
          <input
            id="save-search-name"
            className="field"
            maxLength={SEARCH_NAME_MAX_LENGTH}
            value={name}
            onChange={(event) => setDraft({ name: event.target.value }, event.target.value.trim() !== '')}
          />
        </Field>
        <div className="flex gap-2">
          <Button type="submit" disabled={create.isPending}>
            {create.isPending ? 'Зберігаємо…' : 'Зберегти'}
          </Button>
          <Button
            type="button"
            variant="ghost"
            onClick={() => {
              discardDraft(key)
              setOpened(false)
              setError(null)
            }}
          >
            Скасувати
          </Button>
        </div>
      </fieldset>
    </form>
  )
}

function describeFailure(error: unknown): string {
  if (error instanceof ApiFailure) {
    if (error.status === 422) return 'Сервер не прийняв цей набір фільтрів або назву. Змініть їх і повторіть.'
    if (error.status === 429) return `Забагато запитів. Спробуйте через ${error.retryAfterSeconds ?? 'кілька'} с.`
  }
  return 'Не вдалося зберегти запит. Спробуйте ще раз.'
}
