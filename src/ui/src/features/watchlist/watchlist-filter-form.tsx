import { useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Field } from '@/components/form-field'
import { Button } from '@/components/ui/button'
import { SearchSelect } from '@/components/ui/search-select'
import { Select } from '@/components/ui/select'
import { AMOUNT_BAND_LABELS } from '@/features/tenders/codes'
import { filtersQuery } from '@/features/tenders/dictionary'
import {
  WATCHLIST_AMOUNT_BANDS,
  defaultWatchlistFilters,
  validateWatchlistFilters,
  type WatchlistFilters,
} from './filters'
import { LEVELS, RULES, type RuleCode } from './rules'

const CYRILLIC = /[А-Яа-яІіЇїЄєҐґ]/u

/** Чернетка фільтрів черги; застосовується кнопкою, як і фільтри стрічки процедур. */
export function WatchlistFilterForm({
  filters,
  onApply,
}: {
  filters: WatchlistFilters
  onApply: (next: WatchlistFilters) => void
}) {
  const [draft, setDraft] = useState(filters)
  const [errors, setErrors] = useState<ReturnType<typeof validateWatchlistFilters>>({})
  const dictionary = useQuery(filtersQuery)
  const regionOptions =
    dictionary.data?.data.dimensions
      .find(({ id }) => id === 'region')
      ?.values.filter((item) => item.coverage.observed > 0 && CYRILLIC.test(item.label)) ?? []

  function patch(values: Partial<WatchlistFilters>) {
    setDraft((current) => ({ ...current, ...values }))
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const found = validateWatchlistFilters(draft)
    setErrors(found)
    if (Object.keys(found).length === 0) onApply(draft)
  }

  return (
    <form
      aria-label="Фільтри черги"
      className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-5"
      onSubmit={submit}
      noValidate
    >
      <Field id="watchlist-level" label="Рівень">
        <Select
          id="watchlist-level"
          value={draft.level}
          onValueChange={(value) => patch({ level: value as WatchlistFilters['level'] })}
        >
          <option value="">Типовий список: I-1 та I-2</option>
          {([1, 2, 3] as const).map((level) => (
            <option key={level} value={String(level)}>
              {`${LEVELS[level].label}: ${LEVELS[level].meaning.toLocaleLowerCase('uk-UA')}`}
            </option>
          ))}
        </Select>
      </Field>
      <Field id="watchlist-rule" label="Правило">
        <Select
          id="watchlist-rule"
          value={draft.rule}
          onValueChange={(value) => patch({ rule: value as WatchlistFilters['rule'] })}
        >
          <option value="">Будь-яке</option>
          {(Object.keys(RULES) as RuleCode[]).map((code) => (
            <option key={code} value={code.toLowerCase()}>
              {`${code}: ${RULES[code].name}`}
            </option>
          ))}
        </Select>
      </Field>
      <Field id="watchlist-amount" label="Очікувана вартість">
        <Select
          id="watchlist-amount"
          value={draft.amountBand}
          onValueChange={(value) => patch({ amountBand: value as WatchlistFilters['amountBand'] })}
        >
          <option value="">Будь-яка</option>
          {WATCHLIST_AMOUNT_BANDS.map((band) => (
            <option key={band} value={band}>
              {AMOUNT_BAND_LABELS[band] ?? band}
            </option>
          ))}
        </Select>
      </Field>
      <Field id="watchlist-region" label="Регіон замовника">
        <SearchSelect
          id="watchlist-region"
          label="Регіон замовника"
          value={draft.region}
          disabled={dictionary.isPending || dictionary.isError}
          onValueChange={(region) => patch({ region })}
          options={[
            { value: '', label: 'Усі регіони' },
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
      <Field id="watchlist-cpv2" label="Розділ CPV" hint="Дві перші цифри коду, наприклад 09" error={errors.cpv2}>
        <input
          id="watchlist-cpv2"
          inputMode="numeric"
          maxLength={2}
          className="field font-mono"
          value={draft.cpv2}
          aria-invalid={errors.cpv2 ? true : undefined}
          onChange={(event) => patch({ cpv2: event.target.value.trim() })}
        />
      </Field>
      {dictionary.isError && (
        <div role="alert" className="flex flex-wrap items-center gap-3 sm:col-span-2 lg:col-span-3 2xl:col-span-5">
          <p className="text-sm text-attention">Не вдалося завантажити перелік регіонів.</p>
          <Button variant="outline" onClick={() => void dictionary.refetch()}>
            Повторити завантаження
          </Button>
        </div>
      )}
      <div className="flex flex-wrap items-end gap-3 sm:col-span-2 lg:col-span-3 2xl:col-span-5">
        <Button type="submit">Застосувати</Button>
        <Button
          variant="outline"
          onClick={() => {
            setDraft(defaultWatchlistFilters)
            setErrors({})
            onApply(defaultWatchlistFilters)
          }}
        >
          Скинути фільтри
        </Button>
      </div>
    </form>
  )
}
