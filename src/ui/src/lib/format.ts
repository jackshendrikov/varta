import type { components } from './api/schema'

const counts = new Intl.NumberFormat('uk-UA')
const dates = new Intl.DateTimeFormat('uk-UA', { timeZone: 'Europe/Kyiv' })
const dateTimes = new Intl.DateTimeFormat('uk-UA', { dateStyle: 'short', timeStyle: 'short', timeZone: 'Europe/Kyiv' })

export function formatCount(value: number | null) {
  return value === null ? 'Немає даних' : counts.format(value)
}

export function formatDate(value: string | null) {
  return value === null ? 'Дата невідома' : dates.format(new Date(value))
}

export function formatDateTime(value: string) {
  return dateTimes.format(new Date(value))
}

export function formatMoney(value: components['schemas']['Money'] | null) {
  if (value === null) return 'Немає даних'
  // Decimal залишається рядком, щоб великі суми не втрачали копійки.
  if (!/^\d+\.\d{2}$/.test(value.amount)) throw new TypeError('Некоректна сума')
  const [integer = '', fraction] = value.amount.split('.')
  const currency = value.currency === 'UAH' ? 'грн' : value.currency
  return `${counts.format(BigInt(integer))},${fraction}\u00a0${currency}`
}

/** Скорочує лише представлення суми; розрахунок округлення лишається у цілих копійках. */
export function formatCompactMoney(value: components['schemas']['Money'] | null): string {
  const exact = formatMoney(value)
  if (!value) return exact
  const cents = BigInt(value.amount.replace('.', ''))
  for (const [divisor, unit] of [
    [1_000_000_000_000n, 'трлн'],
    [1_000_000_000n, 'млрд'],
    [1_000_000n, 'млн'],
  ] as const) {
    if (cents < divisor * 100n) continue
    const rounded = (cents + divisor / 2n) / divisor
    const integer = counts.format(rounded / 100n)
    const fraction = String(rounded % 100n).padStart(2, '0')
    const currency = value.currency === 'UAH' ? 'грн' : value.currency
    return `${integer},${fraction} ${unit} ${currency}`
  }
  return exact
}
