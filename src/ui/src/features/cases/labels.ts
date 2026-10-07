import type { CaseStatus } from './use-cases'

export const CASE_STATUSES: readonly CaseStatus[] = ['saved', 'in_progress', 'completed']

export const CASE_STATUS_LABELS: Record<CaseStatus, string> = {
  saved: 'Збережено',
  in_progress: 'У роботі',
  completed: 'Завершено',
}

/** Обмеження полів збігаються з контрактом API. */
export const NOTE_MAX_LENGTH = 5000
export const REASON_MAX_LENGTH = 5000
export const EVIDENCE_MAX_COUNT = 20
export const EVIDENCE_REFERENCE_MAX_LENGTH = 2048
export const EVIDENCE_DESCRIPTION_MAX_LENGTH = 5000
