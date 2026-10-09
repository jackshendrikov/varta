// Публічна сторінка моніторингів закупівлі на Prozorro; якір веде до конкретного моніторингу.
const PROZORRO_TENDER_URL = 'https://prozorro.gov.ua/uk/tender/'
const TENDER_CODE = /^UA-\d{4}-\d{2}-\d{2}-\d{6}-[a-z]$/
const MONITORING_KEY = /^[0-9a-f]{32}$/

/**
 * Посилання на моніторинг на Prozorro: потрібні публічний код закупівлі (UA-...) і ключ моніторингу.
 * Без будь-якого з них адреси немає, і вона не вигадується.
 */
export function monitoringHref(tenderCode: string | null | undefined, monitoringId: string): string | null {
  if (!tenderCode || !TENDER_CODE.test(tenderCode) || !MONITORING_KEY.test(monitoringId)) return null
  return `${PROZORRO_TENDER_URL}${tenderCode}/monitorings#monitoring-${monitoringId}`
}
