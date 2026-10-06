import type { components } from '@/lib/api/schema'

/** Підписи режиму розкриття; «відкладено» пояснює, чому дані не порівнюються в часі. */
export const DISCLOSURE_LABELS: Record<
  components['schemas']['TenderSummary']['disclosure'],
  string
> = {
  mandatory: 'Розкриття обов’язкове',
  voluntary: 'Розкриття добровільне',
  deferred: 'Відкладено законом',
  unknown: 'Режим розкриття невідомий',
}
