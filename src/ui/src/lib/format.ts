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
