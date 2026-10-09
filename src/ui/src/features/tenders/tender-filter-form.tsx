import { useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { SearchSelect } from '@/components/ui/search-select'
import { INDICATOR_LABELS } from './indicator-labels'
import { METHOD_LABELS } from './codes'
import { Field } from '@/components/form-field'
import { filtersQuery } from './dictionary'
import { MONITORING_STATUSES, defaultTenderFilters, validateTenderFilters, type TenderFilters } from './filters'

/** Чернетка фільтрів; застосовується лише кнопкою, а при зміні адреси перемальовується. */
const MONITORING_LABELS: Record<(typeof MONITORING_STATUSES)[number], string> = {
  active: 'Активний',
  addressed: 'Враховано',
  declined: 'Відхилено',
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
  stratified = true,
}: {
  filters: TenderFilters
  onApply: (next: TenderFilters) => void
  // Групи пріоритету існують лише в публікації з групами схожих закупівель.
  stratified?: boolean
}) {
  const [draft, setDraft] = useState(filters)
  const [errors, setErrors] = useState<ReturnType<typeof validateTenderFilters>>({})
  const regions = useQuery(filtersQuery)
  const regionDimension = regions.data?.data.dimensions.find(({ id }) => id === 'region')
  const indicatorDimension = regions.data?.data.dimensions.find(({ id }) => id === 'indicator')
  const binaryIndicators = new Set(
    regions.data?.data.dimensions.find(({ id }) => id === 'binary_indicator')?.values.map(({ value }) => value),
  )
  const selectedIndicator = indicatorDimension?.values.find(({ value }) => value === draft.indicator)
  const regionOptions =
    regionDimension?.values.filter((item) => item.coverage.observed > 0 && /[А-Яа-яІіЇїЄєҐґ]/u.test(item.label)) ?? []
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
      aria-label="Фільтри процедур"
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
      <Field id="filter-cpv" label="Код CPV" hint="П’ять цифр, наприклад 09130" error={errors.cpv}>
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
        <SearchSelect
          id="filter-region"
          label="Регіон"
          value={draft.region}
          disabled={regions.isPending || regions.isError}
          onValueChange={(region) => patch({ region })}
          options={[
            { value: '', label: 'Усі регіони' },
            { value: 'unknown', label: 'Регіон не вказано' },
            ...regionOptions.map((item) => ({
              value: item.value,
              label: item.label,
              description:
                regionOptions.filter((other) => other.label === item.label).length > 1
                  ? `Значення у джерелі: ${item.value}`
                  : undefined,
            })),
          ]}
        />
      </Field>
      <Field id="filter-category" label="Категорія предмета">
        <Select
          id="filter-category"
          className="field"
          value={draft.category}
          onValueChange={(value) => patch({ category: value })}
        >
          <option value="">Усі категорії</option>
          <option value="goods">Товари</option>
          <option value="services">Послуги</option>
          <option value="works">Роботи</option>
        </Select>
      </Field>
      <Field id="filter-disclosure" label="Розкриття">
        <Select
          id="filter-disclosure"
          className="field"
          value={draft.disclosure}
          onValueChange={(value) => patch({ disclosure: value })}
        >
          <option value="">Будь-яке</option>
          <option value="mandatory">Обов’язкове</option>
          <option value="voluntary">Добровільне (дані неповні)</option>
          <option value="deferred">Відкладено законом</option>
        </Select>
      </Field>
      <Field id="filter-amount-min" label="Сума від, грн" error={errors.amountMin}>
        <input
          id="filter-amount-min"
          inputMode="decimal"
          className="field"
          value={draft.amountMin}
          aria-invalid={errors.amountMin ? true : undefined}
          onChange={(event) => patch({ amountMin: event.target.value.trim() })}
        />
      </Field>
      <Field id="filter-amount-max" label="Сума до, грн" error={errors.amountMax}>
        <input
          id="filter-amount-max"
          inputMode="decimal"
          className="field"
          value={draft.amountMax}
          aria-invalid={errors.amountMax ? true : undefined}
          onChange={(event) => patch({ amountMax: event.target.value.trim() })}
        />
      </Field>
      <Field id="filter-procurement-type" label="Спосіб закупівлі" error={errors.procurementMethodType}>
        <Select
          id="filter-procurement-type"
          className="field"
          value={draft.procurementMethodType}
          onValueChange={(value) => patch({ procurementMethodType: value })}
        >
          <option value="">Усі способи</option>
          {draft.procurementMethodType && !METHOD_LABELS[draft.procurementMethodType] && (
            <option value={draft.procurementMethodType}>Код {draft.procurementMethodType}</option>
          )}
          {Object.entries(METHOD_LABELS).map(([code, label]) => (
            <option key={code} value={code}>
              {label}
            </option>
          ))}
        </Select>
      </Field>
      <Field id="filter-enriched" label="Додаткові дані Prozorro">
        <Select
          id="filter-enriched"
          className="field"
          value={draft.enriched}
          onValueChange={(value) => patch({ enriched: value })}
        >
          <option value="">Не враховувати</option>
          <option value="true">Є додаткові дані</option>
          <option value="false">Без додаткових даних</option>
        </Select>
      </Field>
      <Field id="filter-monitoring" label="Статус моніторингу">
        <Select
          id="filter-monitoring"
          className="field"
          value={draft.monitoringStatus}
          onValueChange={(value) => patch({ monitoringStatus: value })}
        >
          <option value="">Будь-який</option>
          {MONITORING_STATUSES.map((status) => (
            <option key={status} value={status}>
              {MONITORING_LABELS[status]}
            </option>
          ))}
        </Select>
      </Field>
      <Field id="filter-indicator" label="Сигнал" error={errors.indicator}>
        <SearchSelect
          id="filter-indicator"
          label="Сигнал"
          value={draft.indicator}
          disabled={regions.isPending || regions.isError}
          aria-invalid={errors.indicator ? true : undefined}
          onValueChange={(indicator) => patch({ indicator, indicatorState: '' })}
          options={[
            { value: '', label: 'Будь-який' },
            ...(indicatorDimension?.values.map((item) => ({
              value: item.value,
              label: INDICATOR_LABELS[item.value] ?? item.label.split(/[.;]/)[0] ?? item.value,
              description: item.label,
            })) ?? []),
          ]}
        />
        {selectedIndicator && (
          <details className="text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer text-primary">Про цей сигнал</summary>
            <p>{selectedIndicator.label}</p>
          </details>
        )}
      </Field>
      <Field
        id="filter-indicator-state"
        label="Значення сигналу"
        hint={
          !draft.indicator
            ? 'Спочатку оберіть сигнал'
            : binaryIndicators.has(draft.indicator)
              ? 'Спрацювання означає збіг з правилом, а не доведене порушення'
              : 'Цей показник числовий, тож можна відібрати лише відоме чи невідоме значення'
        }
      >
        <Select
          id="filter-indicator-state"
          className="field"
          value={draft.indicatorState}
          disabled={!draft.indicator}
          onValueChange={(value) => patch({ indicatorState: value })}
        >
          <option value="">Значення відоме</option>
          <option value="missing">Значення невідоме</option>
          {binaryIndicators.has(draft.indicator) && <option value="signal">Спрацював</option>}
          {binaryIndicators.has(draft.indicator) && <option value="no_signal">Не спрацював</option>}
        </Select>
      </Field>
      {isScored && stratified && (
        <Field
          id="filter-priority-band"
          label="Група пріоритету"
          hint="Порядкова група серед схожих за сумою, не ймовірність"
        >
          <Select
            id="filter-priority-band"
            className="field"
            value={draft.priorityBand}
            onValueChange={(value) => patch({ priorityBand: value })}
          >
            <option value="">Будь-яка</option>
            <option value="A">A: найвищий пріоритет</option>
            <option value="B">B: середній пріоритет</option>
            <option value="C">C: найнижчий пріоритет</option>
          </Select>
        </Field>
      )}
      {regions.isPending && (
        <p role="status" className="text-xs text-muted-foreground sm:col-span-2 xl:col-span-4">
          Завантажуємо регіони й сигнали…
        </p>
      )}
      {regions.isError && (
        <div role="alert" className="flex flex-wrap items-center gap-3 sm:col-span-2 xl:col-span-4">
          <p className="text-sm text-attention">Не вдалося завантажити довідники.</p>
          <Button variant="outline" onClick={() => void regions.refetch()}>
            Повторити завантаження
          </Button>
        </div>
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
