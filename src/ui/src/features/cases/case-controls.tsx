import { useEffect, type FormEvent } from 'react'
import { Save } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { Field } from '@/components/form-field'
import { Button } from '@/components/ui/button'
import { currentUserQuery } from '@/features/auth/session'
import { ApiFailure, isRevisionConflict } from '@/lib/api/errors'
import { formatDateTime } from '@/lib/format'
import { discardDraft, draftKey, useDraft } from './draft-store'
import { CASE_STATUSES, CASE_STATUS_LABELS, NOTE_MAX_LENGTH } from './labels'
import { useUpdateCase, type Case, type CaseStatus } from './use-cases'

/** Чернетка містить лише поля, яких торкнувся користувач, і версію case, від якої вона почалась. */
type ControlsDraft = { baseRevision: number; status?: CaseStatus; note?: string }

/** Робочий стан перевірки: статус і приватна нотатка. Нотатка не потрапляє в адресу чи localStorage. */
export function CaseControls({ caseItem, caseRefreshing }: { caseItem: Case; caseRefreshing: boolean }) {
  const me = useQuery(currentUserQuery)
  if (!me.data) return null
  return <Controls caseItem={caseItem} caseRefreshing={caseRefreshing} userId={me.data.id} />
}

function Controls({ caseItem, caseRefreshing, userId }: { caseItem: Case; caseRefreshing: boolean; userId: string }) {
  const key = draftKey(userId, 'note', caseItem.id)
  const { draft, setDraft } = useDraft<ControlsDraft>(key)
  const update = useUpdateCase(caseItem.id, key)
  const value = { status: draft?.status ?? caseItem.status, note: draft?.note ?? caseItem.note }
  const changed = value.status !== caseItem.status || value.note !== caseItem.note
  const conflict = isRevisionConflict(update.error)

  useEffect(() => {
    if (draft && !changed && !update.isPending) discardDraft(key)
  }, [draft, changed, update.isPending, key])

  useEffect(() => {
    if (conflict && draft && draft.baseRevision !== caseItem.revision) {
      setDraft({ ...draft, baseRevision: caseItem.revision })
    }
  }, [conflict, draft, caseItem.revision, setDraft])

  function change(patch: { status?: CaseStatus; note?: string }) {
    const next = { ...(draft ?? { baseRevision: caseItem.revision }), ...patch }
    setDraft(
      next,
      (next.status ?? caseItem.status) !== caseItem.status || (next.note ?? caseItem.note) !== caseItem.note,
    )
    if (!update.isIdle && !update.isPending) update.reset()
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (update.isPending || caseRefreshing || !changed || !draft) return
    update.mutate({
      changes: {
        expectedRevision: draft.baseRevision,
        ...(value.status !== caseItem.status ? { status: value.status } : {}),
        ...(value.note !== caseItem.note ? { note: value.note } : {}),
      },
      submitted: draft,
    })
  }

  const failure = update.error ? describeFailure(update.error) : null

  return (
    <form onSubmit={submit} aria-labelledby="case-controls-title">
      <fieldset disabled={update.isPending} className="m-0 min-w-0 space-y-4 border-0 p-0">
        <h3 id="case-controls-title" className="font-semibold">
          Робочий стан
        </h3>
        <Field id="case-status" label="Статус роботи">
          <select
            id="case-status"
            className="field"
            value={value.status}
            onChange={(event) => change({ status: toStatus(event.target.value, caseItem.status) })}
          >
            {CASE_STATUSES.map((status) => (
              <option key={status} value={status}>
                {CASE_STATUS_LABELS[status]}
              </option>
            ))}
          </select>
        </Field>
        <Field
          id="case-note"
          label="Приватна нотатка"
          hint={
            'Робочі записи для себе: що перевірити, які документи запитати. ' +
            'Зберігаються окремо від висновку й видимі лише вам. Не вставляйте персональні дані.'
          }
        >
          <textarea
            id="case-note"
            className="field min-h-28 py-2"
            placeholder="Наприклад: запитати договір і перевірити додатки"
            maxLength={NOTE_MAX_LENGTH}
            value={value.note}
            onChange={(event) => change({ note: event.target.value })}
          />
        </Field>
        {failure && (
          <p role="alert" className="text-sm text-attention">
            {failure}
          </p>
        )}
        {conflict && draft?.note !== undefined && caseItem.note !== draft.note && (
          <details className="text-sm">
            <summary className="min-h-11 cursor-pointer font-semibold">Поточна нотатка на сервері</summary>
            <p className="whitespace-pre-wrap break-words text-muted-foreground">
              {caseItem.note || 'Нотатка порожня.'}
            </p>
          </details>
        )}
        {update.isSuccess && (
          <p role="status" className="text-sm text-primary">
            Збережено на сервері: {formatDateTime(update.data.updated_at)}.
          </p>
        )}
        <Button type="submit" variant="outline" disabled={update.isPending || caseRefreshing || !changed}>
          <Save aria-hidden="true" />
          {update.isPending ? 'Зберігаємо…' : 'Зберегти стан і нотатку'}
        </Button>
      </fieldset>
    </form>
  )
}

function toStatus(value: string, fallback: CaseStatus): CaseStatus {
  return CASE_STATUSES.find((status) => status === value) ?? fallback
}

function describeFailure(error: unknown): string | null {
  if (isRevisionConflict(error)) {
    return (
      'Перевірку змінено в іншій вкладці чи сеансі. Дані оновлено, ваш текст лишився у формі. ' +
      'Перегляньте актуальні значення й збережіть знову.'
    )
  }
  if (error instanceof ApiFailure) {
    if (error.code === 'session_required') return null
    if (error.status === 404) return 'Перевірку не знайдено.'
    if (error.status === 422) return 'Сервер відхилив зміни. Перевірте статус і довжину нотатки.'
    if (error.status === 429) return `Забагато запитів. Спробуйте через ${error.retryAfterSeconds ?? 'кілька'} с.`
  }
  return 'Не вдалося зберегти. Спробуйте ще раз.'
}
