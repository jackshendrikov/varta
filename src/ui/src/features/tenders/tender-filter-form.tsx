import {
  cloneElement,
  isValidElement,
  useState,
  type FormEvent,
  type ReactNode,
} from 'react'
import { useQuery } from '@tanstack/react-query'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api/client'
import { unwrap } from '@/lib/api/errors'
import {
  MONITORING_STATUSES,
  defaultTenderFilters,
  validateTenderFilters,
  type TenderFilters,
} from './filters'

/** Чернетка фільтрів; застосовується лише кнопкою, а при зміні адреси перемальовується. */
const MONITORING_LABELS: Record<(typeof MONITORING_STATUSES)[number], string> =
  {
    active: 'Активний',
    addressed: 'Надано відповідь (статус джерела)',
    declined: 'Відхилено (статус джерела)',
    completed: 'Завершено',
    closed: 'Закрито',
    stopped: 'Зупинено',
    cancelled: 'Скасовано',
    draft: 'Чернетка',
    unknown: 'Статус невідомий',
  }

export function TenderFilterForm({
  filters,
  onApply,
}: {
  filters: TenderFilters
  onApply: (next: TenderFilters) => void
}) {
  const [draft, setDraft] = useState(filters)
  const [errors, setErrors] = useState<
    ReturnType<typeof validateTenderFilters>
  >({})
  const regions = useQuery({
    queryKey: ['filters', 'dictionary'],
    queryFn: async () => unwrap(await api.GET('/api/v1/filters')),
    staleTime: Infinity,
  })
  const regionDimension = regions.data?.data.dimensions.find(
    ({ id }) => id === 'region',
  )
  const indicatorDimension = regions.data?.data.dimensions.find(
    ({ id }) => id === 'indicator',
  )
  const isScored = draft.population === 'scored'

  function patch(values: Partial<TenderFilters>) {
    setDraft((current) => ({ ...current, ...values }))
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const found = validateTenderFilters(draft)
    setErrors(found)
    if (Object.keys(found).length === 0) onApply(draft)
  }

  return (
    <form
      className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4"
      onSubmit={submit}
      noValidate
    >
      <Field id="filter-date-from" label="Дата від">
        <input
          id="filter-date-from"
          type="date"
          className="field"
          value={draft.dateFrom}
          onChange={(event) => patch({ dateFrom: event.target.value })}
        />
      </Field>
      <Field id="filter-date-to" label="Дата до" error={errors.dateTo}>
        <input
          id="filter-date-to"
          type="date"
          className="field"
          value={draft.dateTo}
          aria-invalid={errors.dateTo ? true : undefined}
          onChange={(event) => patch({ dateTo: event.target.value })}
        />
      </Field>
      <Field
        id="filter-cpv"
        label="Код CPV"
        hint="П’ять цифр, наприклад 09130"
        error={errors.cpv}
      >
        <input
          id="filter-cpv"
          inputMode="numeric"
          maxLength={5}
          className="field font-mono"
          value={draft.cpv}
          aria-invalid={errors.cpv ? true : undefined}
          onChange={(event) => patch({ cpv: event.target.value.trim() })}
        />
      </Field>
      <Field id="filter-region" label="Регіон">
        <select
          id="filter-region"
          className="field"
          value={draft.region}
          onChange={(event) => patch({ region: event.target.value })}
        >
          <option value="">Усі регіони</option>
          <option value="unknown">Регіон не вказано</option>
          {regionDimension?.values.map((item) => (
            <option key={item.value} value={item.value}>
              {item.label}
            </option>
          ))}
        </select>
      </Field>
      <Field id="filter-category" label="Категорія предмета">
        <select
          id="filter-category"
          className="field"
          value={draft.category}
          onChange={(event) => patch({ category: event.target.value })}
        >
          <option value="">Усі категорії</option>
          <option value="goods">Товари</option>
          <option value="services">Послуги</option>
          <option value="works">Роботи</option>
        </select>
      </Field>
      <Field id="filter-disclosure" label="Розкриття">
        <select
          id="filter-disclosure"
          className="field"
          value={draft.disclosure}
          onChange={(event) => patch({ disclosure: event.target.value })}
        >
          <option value="">Будь-яке</option>
          <option value="mandatory">Обов’язкове</option>
          <option value="voluntary">
            Добровільне (самовідібрана сукупність)
          </option>
          <option value="deferred">Відкладено законом</option>
        </select>
      </Field>
      <Field
        id="filter-amount-min"
        label="Сума від, грн"
        error={errors.amountMin}
      >
        <input
          id="filter-amount-min"
          inputMode="decimal"
          className="field"
          value={draft.amountMin}
          aria-invalid={errors.amountMin ? true : undefined}
          onChange={(event) => patch({ amountMin: event.target.value.trim() })}
        />
      </Field>
      <Field
        id="filter-amount-max"
        label="Сума до, грн"
        error={errors.amountMax}
      >
        <input
          id="filter-amount-max"
          inputMode="decimal"
          className="field"
          value={draft.amountMax}
          aria-invalid={errors.amountMax ? true : undefined}
          onChange={(event) => patch({ amountMax: event.target.value.trim() })}
        />
      </Field>
      <Field
        id="filter-procurement-type"
        label="Тип процедури"
        hint="Код типу з відкритих даних, наприклад reporting"
        error={errors.procurementMethodType}
      >
        <input
          id="filter-procurement-type"
          className="field font-mono"
          maxLength={256}
          value={draft.procurementMethodType}
          onChange={(event) =>
            patch({ procurementMethodType: event.target.value.trim() })
          }
        />
      </Field>
      <Field id="filter-enriched" label="Збагачення даними">
        <select
          id="filter-enriched"
          className="field"
          value={draft.enriched}
          onChange={(event) => patch({ enriched: event.target.value })}
        >
          <option value="">Не враховувати</option>
          <option value="true">Лише збагачені</option>
          <option value="false">Лише незбагачені</option>
        </select>
      </Field>
      <Field id="filter-monitoring" label="Статус моніторингу">
        <select
          id="filter-monitoring"
          className="field"
          value={draft.monitoringStatus}
          onChange={(event) => patch({ monitoringStatus: event.target.value })}
        >
          <option value="">Будь-який</option>
          {MONITORING_STATUSES.map((status) => (
            <option key={status} value={status}>
              {MONITORING_LABELS[status]}
            </option>
          ))}
        </select>
      </Field>
      <Field id="filter-indicator" label="Індикатор" error={errors.indicator}>
        <select
          id="filter-indicator"
          className="field"
          value={draft.indicator}
          aria-invalid={errors.indicator ? true : undefined}
          onChange={(event) => patch({ indicator: event.target.value })}
        >
          <option value="">Не обмежувати</option>
          {indicatorDimension?.values.map((item) => (
            <option key={item.value} value={item.value}>
              {item.label}
            </option>
          ))}
        </select>
      </Field>
      <Field id="filter-indicator-state" label="Стан індикатора">
        <select
          id="filter-indicator-state"
          className="field"
          value={draft.indicatorState}
          disabled={!draft.indicator}
          onChange={(event) => patch({ indicatorState: event.target.value })}
        >
          <option value="">Значення спостережене</option>
          <option value="missing">Значення відсутнє</option>
          <option value="signal">Сигнал за правилом</option>
          <option value="no_signal">Правило не спрацювало</option>
        </select>
      </Field>
      {isScored && (
        <Field
          id="filter-score-min"
          label="Мінімальний бал"
          hint="Від 0 до 1"
          error={errors.scoreMin}
        >
          <input
            id="filter-score-min"
            inputMode="decimal"
            className="field"
            value={draft.scoreMin}
            aria-invalid={errors.scoreMin ? true : undefined}
            onChange={(event) => patch({ scoreMin: event.target.value.trim() })}
          />
        </Field>
      )}
      <div className="flex flex-wrap items-end gap-3 sm:col-span-2 xl:col-span-4">
        <Button type="submit">Застосувати</Button>
        <Button
          variant="outline"
          onClick={() => {
            setDraft({ ...defaultTenderFilters, population: draft.population })
            setErrors({})
            onApply({ ...defaultTenderFilters, population: draft.population })
          }}
        >
          Скинути фільтри
        </Button>
      </div>
    </form>
  )
}

function Field({
  id,
  label,
  hint,
  error,
  children,
}: {
  id: string
  label: string
  hint?: string
  error?: string
  children: ReactNode
}) {
  const describedBy = [hint && `${id}-hint`, error && `${id}-error`]
    .filter(Boolean)
    .join(' ')
  return (
    <div className="space-y-1.5">
      <label htmlFor={id} className="text-sm font-semibold">
        {label}
      </label>
      {isValidElement<{ 'aria-describedby'?: string }>(children)
        ? cloneElement(children, {
            'aria-describedby': describedBy || undefined,
          })
        : children}
      {hint && !error && (
        <p id={`${id}-hint`} className="text-xs text-muted-foreground">
          {hint}
        </p>
      )}
      {error && (
        <p id={`${id}-error`} role="alert" className="text-xs text-attention">
          {error}
        </p>
      )}
    </div>
  )
}
