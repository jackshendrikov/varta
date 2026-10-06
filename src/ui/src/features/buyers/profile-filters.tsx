import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { isCpv, isRealDate } from './filter-values'
import type { ProfileFilters as Filters } from './use-buyers'

/** Межі опублікованого періоду; поля дат не дають вибрати дату поза ними. */
export type PeriodBounds = { from: string; to: string }

/** Зріз профілю: період і CPV застосовуються лише після перевірки календарного формату. */
export function ProfileFilters({
  value,
  bounds,
  onApply,
}: {
  value: Filters
  bounds: PeriodBounds | null
  onApply: (next: Filters) => void
}) {
  const [dateFrom, setDateFrom] = useState(value.dateFrom ?? '')
  const [dateTo, setDateTo] = useState(value.dateTo ?? '')
  const [cpv, setCpv] = useState(value.cpv ?? '')
  const [error, setError] = useState<string | null>(null)

  function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const problem = validate(dateFrom, dateTo, cpv)
    setError(problem)
    if (problem) return
    onApply({
      dateFrom: dateFrom || null,
      dateTo: dateTo || null,
      cpv: cpv || null,
    })
  }

  function reset() {
    setDateFrom('')
    setDateTo('')
    setCpv('')
    setError(null)
    onApply({ dateFrom: null, dateTo: null, cpv: null })
  }

  return (
    <form onSubmit={submit} aria-label="Зріз профілю" className="space-y-3">
      <div className="flex flex-wrap items-end gap-3 text-sm">
        <label className="flex flex-col">
          <span className="mb-1 text-muted-foreground">Від</span>
          <input
            type="date"
            value={dateFrom}
            min={bounds?.from}
            max={bounds?.to}
            onChange={(event) => setDateFrom(event.target.value)}
            className="rounded-md border px-3 py-2"
          />
        </label>
        <label className="flex flex-col">
          <span className="mb-1 text-muted-foreground">До</span>
          <input
            type="date"
            value={dateTo}
            min={bounds?.from}
            max={bounds?.to}
            onChange={(event) => setDateTo(event.target.value)}
            className="rounded-md border px-3 py-2"
          />
        </label>
        <label className="flex flex-col">
          <span className="mb-1 text-muted-foreground">Код CPV</span>
          <input
            inputMode="numeric"
            maxLength={5}
            value={cpv}
            onChange={(event) => setCpv(event.target.value)}
            className="rounded-md border px-3 py-2"
          />
        </label>
        <Button type="submit">Застосувати</Button>
        <Button type="button" variant="outline" onClick={reset}>
          Скинути
        </Button>
      </div>
      {error && (
        <p role="alert" className="text-sm text-attention">
          {error}
        </p>
      )}
    </form>
  )
}

function validate(
  dateFrom: string,
  dateTo: string,
  cpv: string,
): string | null {
  if (dateFrom && !isRealDate(dateFrom)) return 'Дата «Від» не існує.'
  if (dateTo && !isRealDate(dateTo)) return 'Дата «До» не існує.'
  if (cpv && !isCpv(cpv)) return 'Код CPV — рівно 5 цифр.'
  if (dateFrom && dateTo && dateFrom > dateTo)
    return 'Початок періоду пізніший за кінець.'
  return null
}
