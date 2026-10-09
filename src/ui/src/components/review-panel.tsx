import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Plus, RotateCw, Save, Trash2 } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { Field } from '@/components/form-field'
import { LoadMore } from '@/components/cursor-load-more'
import { ErrorState, LoadingState } from '@/components/states'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { currentUserQuery } from '@/features/auth/session'
import { discardDraft, draftKey, useDraft } from '@/features/cases/draft-store'
import {
  EVIDENCE_DESCRIPTION_MAX_LENGTH,
  EVIDENCE_MAX_COUNT,
  EVIDENCE_REFERENCE_MAX_LENGTH,
  REASON_MAX_LENGTH,
} from '@/features/cases/labels'
import {
  draftFromReview,
  emptyDraft,
  sameContent,
  isSafeUrl,
  newEvidence,
  toReviewInput,
  validateDraft,
  type DraftBase,
  type EvidenceDraft,
  type ReviewDraft,
  type ReviewErrors,
} from '@/features/cases/review-form'
import {
  useCreateReview,
  useReviews,
  useRubric,
  type Case,
  type Review,
  type RubricResponse,
} from '@/features/cases/use-cases'
import { ApiFailure, isRevisionConflict } from '@/lib/api/errors'
import { formatDateTime } from '@/lib/format'
import { cn } from '@/lib/utils'

/**
 * Панель висновку: форма нового висновку чи виправлення та власна історія. Висновок: це думка
 * користувача про сигнал, а не юридичний факт і не незалежна перевірка моделі.
 */
export function ReviewPanel({ caseItem, caseRefreshing }: { caseItem: Case; caseRefreshing: boolean }) {
  const me = useQuery(currentUserQuery)
  if (!me.data) return null
  return <ReviewPanelBody caseItem={caseItem} caseRefreshing={caseRefreshing} userId={me.data.id} />
}

function ReviewPanelBody({
  caseItem,
  caseRefreshing,
  userId,
}: {
  caseItem: Case
  caseRefreshing: boolean
  userId: string
}) {
  const rubric = useRubric()
  const reviews = useReviews(caseItem.id)

  if (rubric.isPending || reviews.isPending) return <LoadingState />
  // Помилка наступної сторінки чи повторного читання не прибирає форму й уже завантажену історію.
  if (rubric.isError || (reviews.isError && reviews.items.length === 0)) {
    const error = rubric.error ?? reviews.error
    return (
      <ErrorState
        correlationId={error instanceof ApiFailure ? error.correlationId : null}
        onRetry={() => {
          void rubric.refetch()
          void reviews.refetch()
        }}
      />
    )
  }

  return (
    <div className="space-y-6">
      <ReviewForm
        caseItem={caseItem}
        caseRefreshing={caseRefreshing}
        userId={userId}
        rubric={rubric.data}
        latest={reviews.items[0] ?? null}
      />
      <ReviewHistory
        rubric={rubric.data}
        items={reviews.items}
        hasNextPage={reviews.hasNextPage}
        busy={reviews.isFetchingNextPage}
        onMore={() => void reviews.fetchNextPage()}
        failed={reviews.isError}
        onRetry={() => void (reviews.hasNextPage ? reviews.fetchNextPage() : reviews.refetch())}
      />
    </div>
  )
}

function ReviewForm({
  caseItem,
  caseRefreshing,
  userId,
  rubric,
  latest,
}: {
  caseItem: Case
  caseRefreshing: boolean
  userId: string
  rubric: RubricResponse
  latest: Review | null
}) {
  const key = draftKey(userId, 'review', caseItem.id)
  const { draft, setDraft } = useDraft<ReviewDraft>(key)
  const create = useCreateReview(caseItem.id, key)
  const [errors, setErrors] = useState<ReviewErrors | null>(null)
  const summaryRef = useRef<HTMLDivElement>(null)
  const correcting = latest !== null
  // Основа нової чернетки: поточна версія case й чинна редакція саме цього автора.
  const base: DraftBase = { revision: caseItem.revision, supersedesId: latest?.id ?? null }
  const categoryCodes = rubric.categories.map((item) => item.code)
  const initial = latest ? draftFromReview(latest, base, categoryCodes) : emptyDraft(base)
  const value = draft ?? initial
  // Чернетка без відмінностей від чинної редакції нічого не захищає й не має блокувати закриття сторінки.
  const dirty = draft !== undefined && !sameContent(draft, initial, false)
  const unchanged = correcting && sameContent(value, initial)
  const conflict = isRevisionConflict(create.error)

  useEffect(() => {
    if (draft && !dirty && !create.isPending) discardDraft(key)
  }, [draft, dirty, create.isPending, key])

  // Після конфлікту й перечитування чернетка переходить на актуальну основу: текст лишається, повтор уже свідомий.
  useEffect(() => {
    if (!conflict || !draft) return
    if (draft.baseRevision !== base.revision || draft.baseSupersedesId !== base.supersedesId) {
      setDraft({ ...draft, baseRevision: base.revision, baseSupersedesId: base.supersedesId })
    }
  }, [conflict, draft, base.revision, base.supersedesId, setDraft])

  // Після невдалої перевірки фокус переходить до зведення помилок.
  useEffect(() => {
    if (errors) summaryRef.current?.focus()
  }, [errors])

  function change(patch: Partial<ReviewDraft>) {
    const next = { ...value, ...patch }
    setDraft(next, !sameContent(next, initial, false))
    setErrors(null)
    if (!create.isIdle && !create.isPending) create.reset()
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (create.isPending || caseRefreshing || unchanged) return
    const found = validateDraft(value)
    setErrors(found)
    if (found) return
    // Знімок зберігається як чернетка: після успіху видаляється саме він, а не чужі пізніші правки.
    setDraft(value)
    create.mutate({ input: toReviewInput(value, rubric.version), submitted: value })
  }

  function updateEvidence(id: string, patch: Partial<EvidenceDraft>) {
    change({ evidence: value.evidence.map((item) => (item.id === id ? { ...item, ...patch } : item)) })
  }

  const selected = rubric.verdicts.find((item) => item.code === value.verdict)
  const failure = create.error ? describeFailure(create.error) : null

  return (
    <form onSubmit={submit} noValidate aria-labelledby="review-form-title">
      {/* Поки запит у дорозі, поля заблоковані: набраний за цей час текст інакше зникав би після відповіді. */}
      <fieldset disabled={create.isPending} className="m-0 min-w-0 space-y-4 border-0 p-0">
        <div className="space-y-2">
          <h3 id="review-form-title" className="font-semibold">
            {correcting ? 'Виправити висновок' : 'Ваш висновок'}
          </h3>
          <p className="text-xs leading-relaxed text-muted-foreground">
            Це ваша думка про сигнал, а не юридичне рішення. Ви бачили бал під час оцінки, тому висновок не є незалежною
            валідацією моделі й не змінює її.
            {correcting && ' Виправлення додається як нова редакція, попередні лишаються в історії.'}
          </p>
          {dirty && (
            <p className="text-xs text-muted-foreground">
              Незбережена чернетка зберігається лише в цій вкладці та зникне після перезавантаження сторінки.
            </p>
          )}
        </div>

        {errors && (
          <div ref={summaryRef} tabIndex={-1} role="alert" className="text-sm text-attention">
            Виправте виділені поля й збережіть знову.
          </div>
        )}

        <fieldset className="space-y-0" aria-describedby={errors?.verdict ? 'review-verdict-error' : undefined}>
          <legend className="text-sm font-semibold">Висновок</legend>
          {rubric.verdicts.map((item) => (
            <label
              key={item.code}
              className={cn(
                'flex min-h-11 cursor-pointer items-center gap-2.5 rounded-md px-2 text-sm sm:min-h-9',
                'hover:bg-muted has-[:checked]:bg-primary-soft',
              )}
            >
              <input
                type="radio"
                name="review-verdict"
                className="size-4 shrink-0 accent-primary"
                checked={value.verdict === item.code}
                onChange={() => change({ verdict: item.code })}
              />
              <span>{item.label}</span>
            </label>
          ))}
          {selected && <p className="text-xs leading-6 text-muted-foreground">{selected.rule}</p>}
          {errors?.verdict && (
            <p id="review-verdict-error" className="text-xs text-attention">
              {errors.verdict}
            </p>
          )}
        </fieldset>

        <Field
          announce={false}
          id="review-category"
          label="Тема перевірки"
          hint={rubric.category_note}
          error={errors?.category}
        >
          <select
            id="review-category"
            className="field"
            value={value.category}
            aria-invalid={Boolean(errors?.category)}
            onChange={(event) => change({ category: event.target.value })}
          >
            <option value="">Оберіть тему</option>
            {rubric.categories.map((item) => (
              <option key={item.code} value={item.code}>
                {item.label}
              </option>
            ))}
          </select>
        </Field>

        <Field
          announce={false}
          id="review-reason"
          label="Обґрунтування"
          hint={
            'Підстава обраного висновку: наведіть факти та поясніть, як вони його підтверджують. ' +
            `Зберігається разом із висновком. ${rubric.reason_rule}`
          }
          error={errors?.reason}
        >
          <textarea
            id="review-reason"
            className="field min-h-32 py-2"
            placeholder="Які факти й джерела стали підставою вашого висновку?"
            maxLength={REASON_MAX_LENGTH}
            value={value.reason}
            aria-invalid={Boolean(errors?.reason)}
            onChange={(event) => change({ reason: event.target.value })}
          />
        </Field>

        <fieldset className="space-y-3">
          <legend className="text-sm font-semibold">Докази</legend>
          <p className="text-xs leading-6 text-muted-foreground">{rubric.evidence_rule}</p>
          {errors?.evidence && <p className="text-xs text-attention">{errors.evidence}</p>}
          {value.evidence.map((item, index) => {
            const problem = errors?.items[item.id]
            return (
              <div key={item.id} className="space-y-3 rounded-lg border border-border p-3">
                <p className="text-xs font-semibold">Доказ {index + 1}</p>
                <Field announce={false} id={`evidence-kind-${item.id}`} label="Тип доказу">
                  <select
                    id={`evidence-kind-${item.id}`}
                    className="field"
                    value={item.kind}
                    onChange={(event) =>
                      updateEvidence(item.id, { kind: event.target.value === 'field' ? 'field' : 'url' })
                    }
                  >
                    <option value="url">Посилання</option>
                    <option value="field">Поле знімка</option>
                  </select>
                </Field>
                <Field
                  id={`evidence-reference-${item.id}`}
                  label={item.kind === 'url' ? 'Адреса' : 'Шлях до поля'}
                  error={problem?.reference}
                >
                  <input
                    id={`evidence-reference-${item.id}`}
                    className="field font-mono"
                    value={item.reference}
                    maxLength={EVIDENCE_REFERENCE_MAX_LENGTH}
                    aria-invalid={Boolean(problem?.reference)}
                    onChange={(event) => updateEvidence(item.id, { reference: event.target.value })}
                  />
                </Field>
                <Field
                  announce={false}
                  id={`evidence-description-${item.id}`}
                  label="Що це підтверджує"
                  error={problem?.description}
                >
                  <textarea
                    id={`evidence-description-${item.id}`}
                    className="field min-h-20 py-2"
                    maxLength={EVIDENCE_DESCRIPTION_MAX_LENGTH}
                    value={item.description}
                    aria-invalid={Boolean(problem?.description)}
                    onChange={(event) => updateEvidence(item.id, { description: event.target.value })}
                  />
                </Field>
                <Button
                  type="button"
                  variant="ghost"
                  aria-label={`Прибрати доказ ${index + 1}`}
                  onClick={() => change({ evidence: value.evidence.filter((entry) => entry.id !== item.id) })}
                >
                  <Trash2 aria-hidden="true" />
                  Прибрати
                </Button>
              </div>
            )
          })}
          <Button
            type="button"
            variant="outline"
            disabled={value.evidence.length >= EVIDENCE_MAX_COUNT}
            onClick={() => change({ evidence: [...value.evidence, newEvidence()] })}
          >
            <Plus aria-hidden="true" />
            Додати доказ
          </Button>
        </fieldset>

        {failure && (
          <p role="alert" className="text-sm text-attention">
            {failure}
          </p>
        )}
        {unchanged && !create.isSuccess && (
          <p className="text-xs text-muted-foreground">
            Змін щодо чинної редакції немає: змініть висновок, щоб виправити його.
          </p>
        )}
        {create.isSuccess && (
          <p role="status" className="text-sm text-primary">
            Висновок збережено на сервері: {formatDateTime(create.data.created_at)}.
          </p>
        )}

        <Button type="submit" disabled={create.isPending || caseRefreshing || unchanged}>
          <Save aria-hidden="true" />
          {create.isPending ? 'Зберігаємо…' : correcting ? 'Зберегти виправлення' : 'Зберегти висновок'}
        </Button>
      </fieldset>
    </form>
  )
}

function ReviewHistory({
  rubric,
  items,
  hasNextPage,
  busy,
  onMore,
  failed,
  onRetry,
}: {
  rubric: RubricResponse
  items: Review[]
  hasNextPage: boolean
  busy: boolean
  onMore: () => void
  failed: boolean
  onRetry: () => void
}) {
  const verdictLabel = (code: string) => rubric.verdicts.find((item) => item.code === code)?.label ?? code
  const categoryLabel = (code: string) => rubric.categories.find((item) => item.code === code)?.label ?? code

  return (
    <section aria-labelledby="review-history-title" className="space-y-3">
      <h3 id="review-history-title" className="font-semibold">
        Історія висновків
      </h3>
      {failed && (
        <div role="alert" className="flex flex-wrap items-center gap-3 text-sm text-attention">
          <p>Не вдалося оновити історію: показано лише завантажені записи, чинна редакція може бути застарілою.</p>
          <Button variant="outline" onClick={onRetry}>
            <RotateCw aria-hidden="true" />
            Спробувати знову
          </Button>
        </div>
      )}
      {items.length === 0 ? (
        <p className="text-sm text-muted-foreground">Ви ще не зберігали висновок для цієї перевірки.</p>
      ) : (
        <ol className="space-y-3">
          {items.map((review, index) => (
            <li key={review.id} className="space-y-2 rounded-lg border border-border p-3 text-sm">
              <div className="flex flex-wrap items-center gap-2">
                <strong>{verdictLabel(review.verdict)}</strong>
                {index === 0 && <Badge>Чинна редакція</Badge>}
                {review.supersedes_id && <Badge>Виправлення</Badge>}
                <span className="text-xs text-muted-foreground">{formatDateTime(review.created_at)}</span>
              </div>
              <p className="text-xs text-muted-foreground">
                Тема: {categoryLabel(review.category)}. Модель {review.model_id}, дані {review.dataset_id}. Бал був
                видимий під час оцінки.
              </p>
              <p className="whitespace-pre-wrap break-words">{review.reason}</p>
              {review.evidence.length > 0 && (
                <ul aria-label="Докази" className="space-y-1">
                  {review.evidence.map((item, position) => (
                    <li key={`${position}:${item.kind}:${item.reference}`} className="break-words">
                      {item.kind === 'url' && isSafeUrl(item.reference) ? (
                        <a
                          href={item.reference}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-primary underline-offset-4 hover:underline"
                        >
                          {item.reference}
                        </a>
                      ) : (
                        <code className="font-mono text-xs">{item.reference}</code>
                      )}
                      <span className="block text-xs text-muted-foreground">{item.description}</span>
                    </li>
                  ))}
                </ul>
              )}
            </li>
          ))}
        </ol>
      )}
      <LoadMore visible={hasNextPage} busy={busy} count={items.length} onClick={onMore} />
    </section>
  )
}

function describeFailure(error: unknown): string | null {
  if (!(error instanceof ApiFailure)) return 'Не вдалося зберегти. Спробуйте ще раз.'
  switch (error.code) {
    case 'revision_conflict':
      return (
        'Перевірку або висновок змінено в іншій вкладці чи сеансі. Дані оновлено, ваш текст лишився у формі. ' +
        'Перегляньте чинну редакцію й збережіть знову.'
      )
    case 'idempotency_conflict':
      return 'Цей запит уже виконувався з іншим змістом. Збережіть висновок знову.'
    case 'resource_not_found':
      return 'Перевірку не знайдено.'
    case 'session_required':
      // Сесія завершилась: вхід повертає сюди, а чернетка лишається у вкладці.
      return null
    default:
      if (error.status === 422) {
        return error.fields.some((field) => field.includes('evidence'))
          ? 'Сервер відхилив докази. Перевірте адреси посилань і шляхи до полів.'
          : 'Сервер відхилив висновок. Перевірте обґрунтування, тему й докази; ' +
              'шлях до поля знімка має існувати в збереженому знімку.'
      }
      if (error.status === 429) return `Забагато запитів. Спробуйте через ${error.retryAfterSeconds ?? 'кілька'} с.`
      return 'Не вдалося зберегти. Спробуйте ще раз.'
  }
}
