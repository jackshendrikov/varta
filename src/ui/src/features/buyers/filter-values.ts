/** Календарна дата у форматі YYYY-MM-DD; 2024-13-45 відкидається, а не переноситься. */
export function isRealDate(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false
  const date = new Date(`${value}T00:00:00Z`)
  return (
    !Number.isNaN(date.getTime()) && date.toISOString().slice(0, 10) === value
  )
}

/** Код CPV для зрізу профілю: рівно 5 цифр, як приймає сервер. */
export function isCpv(value: string): boolean {
  return /^\d{5}$/.test(value)
}
