/** Підписи станів і причин для профілю замовника; сирі коди не виводяться. */
export const MONTHLY_STATE_LABELS: Record<string, string> = {
  observed: 'Спостережено',
  unobserved: 'Немає даних',
  censored: 'Неповні дані',
}

export const CONCENTRATION_STATE_LABELS: Record<string, string> = {
  observed: 'Спостережено',
  censored: 'Неповні дані',
  missing: 'Немає даних',
}

/** Причини неповного вікна концентрації за прапорцями сервера; без прапорців лишається текст сервера. */
export function concentrationReason(point: {
  reason: string | null
  left_censored: boolean
  deferred_censored: boolean
}): string | undefined {
  const parts = [
    point.left_censored && 'вікно починається раніше, ніж наявні дані',
    point.deferred_censored && 'частину договорів розкрито з відкладенням',
  ].filter(Boolean)
  if (parts.length > 0) return `Причина: ${parts.join('; ')}`
  return point.reason ?? undefined
}

/** Виключення з активності за типом розкриття; коди сервера лишаються в даних, а не в тексті. */
export const EXCLUSION_LABELS: Record<string, string> = {
  deferred_not_comparable: 'Відкладене розкриття (не порівнюється)',
  voluntary_not_comparable: 'Добровільне розкриття, до 50 тис. (не порівнюється)',
  unknown_not_comparable: 'Режим розкриття невідомий (не порівнюється)',
}

export const ATTRIBUTION_LABELS: Record<string, string> = {
  known: 'Визначено',
  unattributed: 'Визначено частково',
}

export const TEMPORAL_LABELS: Record<string, string> = {
  before_focal: 'До дати процедури',
  on_or_after_focal: 'Після дати процедури',
  unknown: 'Час невідомий',
}

export const SERIES_WINDOW_OPTIONS = [
  { value: 30, label: '30 днів' },
  { value: 90, label: '90 днів' },
  { value: 365, label: '365 днів' },
] as const
