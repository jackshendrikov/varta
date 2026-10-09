import type { components } from '@/lib/api/schema'

/** Пояснення, чому процедура не оцінена; спільне для стрічки, шухлядки і картки. */
export const UNAVAILABLE_REASONS: Record<components['schemas']['ScoreReason'], string> = {
  outside_published_cohort: 'Поза опублікованим набором оцінок',
  outside_model_support:
    'Модель оцінює лише процедури з обов’язковим розкриттям у гривні із сумою приблизно від 99,5 тис. ' +
    'до 105 млн грн; ця процедура під ці умови не підпадає',
  insufficient_inputs: 'Недостатньо вхідних даних для оцінки',
  not_in_snapshot: 'Немає в поточних даних',
  unknown: 'Причина відсутності оцінки невідома',
}

/** Підписи режиму розкриття; «відкладено» пояснює, чому дані не порівнюються в часі. */
export const DISCLOSURE_LABELS: Record<components['schemas']['TenderSummary']['disclosure'], string> = {
  mandatory: 'Розкриття обов’язкове',
  voluntary: 'Розкриття добровільне',
  deferred: 'Відкладено законом',
  unknown: 'Режим розкриття невідомий',
}

/** Підписи категорій закупівлі; сирий код у інтерфейсі не показуємо. */
export const CATEGORY_LABELS: Record<string, string> = {
  goods: 'Товари',
  services: 'Послуги',
  works: 'Роботи',
}

/** Причини, чому пояснення не показано, коли сервер повертає явну відповідь без помилки. */
export const EXPLANATION_UNAVAILABLE_LABELS: Record<string, string> = {
  explanation_not_published: 'пояснення для цієї процедури ще не опубліковано',
  outside_published_cohort: 'процедура не входить до опублікованого набору оцінок',
}

/** Підписи статусів моніторингу; сирий статус джерела показується окремо. */
export const MONITORING_STATUSES: Record<components['schemas']['Monitoring']['status'], string> = {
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
