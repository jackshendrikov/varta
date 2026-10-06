import { describe, expect, it } from 'vitest'
import { concentrationChartRows, monthlyChartRows } from './chart-data'

const coverage = {
  observed: 1,
  eligible: 1,
  unit: 'procedures',
  status: 'complete' as const,
  reason: null,
}

describe('дані графіків профілю замовника', () => {
  it('залишає непостережений місяць без значення, а не з нулем', () => {
    const rows = monthlyChartRows([
      {
        month: '2024-01',
        state: 'observed',
        count: 3,
        amount: null,
        coverage,
        disclosure: 'mandatory',
        reason: null,
      },
      {
        month: '2024-02',
        state: 'unobserved',
        count: null,
        amount: null,
        coverage,
        disclosure: 'mandatory',
        reason: null,
      },
    ])

    expect(rows.map((row) => row.count)).toEqual([3, null])
  })

  it('розриває лінію на цензурованій точці концентрації', () => {
    const rows = concentrationChartRows([
      {
        as_of: '2024-01-01',
        state: 'observed',
        hhi: 0.42,
        top_supplier_share: 0.6,
        window_days: 365,
        window_start: '2023-01-01',
        support: 12,
        reason: null,
        coverage,
        award_dates_observed: 12,
        left_censored: false,
        deferred_censored: false,
        date_field: 'regime_date',
      },
      {
        as_of: '2024-02-01',
        state: 'censored',
        hhi: null,
        top_supplier_share: null,
        window_days: 365,
        window_start: '2023-02-01',
        support: 0,
        reason: 'left_censored',
        coverage,
        award_dates_observed: 0,
        left_censored: true,
        deferred_censored: false,
        date_field: 'regime_date',
      },
    ])

    expect(rows.map((row) => row.hhi)).toEqual([0.42, null])
    expect(rows.map((row) => row.topShare)).toEqual([0.6, null])
  })
})
