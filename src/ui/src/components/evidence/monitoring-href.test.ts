import { describe, expect, it } from 'vitest'
import { monitoringHref } from './monitoring-href'

const key = '0123456789abcdef0123456789abcdef'

describe('посилання на моніторинг', () => {
  it('веде на сторінку моніторингів закупівлі на Prozorro з якорем моніторингу', () => {
    expect(monitoringHref('UA-2025-06-23-005819-a', key)).toBe(
      `https://prozorro.gov.ua/uk/tender/UA-2025-06-23-005819-a/monitorings#monitoring-${key}`,
    )
  })

  it('без публічного коду закупівлі або з ключем іншого вигляду адреси не вигадує', () => {
    expect(monitoringHref(null, key)).toBeNull()
    expect(monitoringHref(undefined, key)).toBeNull()
    // Внутрішній ідентифікатор процедури не є публічним кодом.
    expect(monitoringHref('fedcba9876543210fedcba9876543210', key)).toBeNull()
    expect(monitoringHref('UA-2025-06-23-005819-a', 'm-1')).toBeNull()
    expect(monitoringHref('UA-2025-06-23-005819-a', key.toUpperCase())).toBeNull()
  })
})
