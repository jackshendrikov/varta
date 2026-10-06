/** Підписи станів і причин для профілю замовника; сирі коди не виводяться. */
export const MONTHLY_STATE_LABELS: Record<string, string> = {
  observed: 'Спостережено',
  unobserved: 'Немає даних',
  censored: 'Цензуровано',
}

export const CONCENTRATION_STATE_LABELS: Record<string, string> = {
  observed: 'Спостережено',
  censored: 'Цензуровано',
  missing: 'Немає даних',
}

/** Причини цензурування з таблиці концентрації; невідома причина показується нейтрально. */
export const CONCENTRATION_REASON_LABELS: Record<string, string> = {
  left_censored: 'Цензуровано: ліва межа даних',
  deferred_censored: 'Цензуровано: відкладене розкриття',
}

/** Виключення з активності за типом розкриття; коди сервера лишаються в даних, а не в тексті. */
export const EXCLUSION_LABELS: Record<string, string> = {
  deferred_not_comparable: 'Відкладене розкриття (не порівнюється)',
  voluntary_not_comparable:
    'Добровільне розкриття, до 50 тис. (не порівнюється)',
}

export const ATTRIBUTION_LABELS: Record<string, string> = {
  known: 'Атрибуцію визначено',
  unattributed: 'Частково атрибутовано',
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
