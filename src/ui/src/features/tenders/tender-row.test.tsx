import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import { TenderRow, type TenderSummary } from './tender-row'

function tender(overrides: Partial<TenderSummary> = {}): TenderSummary {
  return {
    id: '00000000000000000000000000000001',
    code: 'SYNTH-1',
    title: 'Синтетична закупівля',
    buyer: { id: '00012345', name: 'Синтетичний замовник' },
    regime_date: '2025-03-01',
    cpv: '09130',
    region: null,
    category: 'goods',
    segment: 'A',
    disclosure: 'mandatory',
    enriched: true,
    procurement_method_type: 'reporting',
    tender_value: { amount: '75000.00', currency: 'UAH' },
    reference_n: 1000,
    score: '0.612345678',
    score_unavailable_reason: null,
    tail_count: 10,
    tail_share: 0.01,
    top_1pct: false,
    stratum: 'A:50k_100k',
    stratum_n: 500,
    stratum_percentile: 0.93,
    priority_band: 'A',
    subject_signals: null,
    ...overrides,
  }
}

function renderRow(value: TenderSummary) {
  return render(
    <MemoryRouter>
      <TenderRow tender={value} onOpen={vi.fn()} />
    </MemoryRouter>,
  )
}

describe('рядок стрічки', () => {
  it('показує групу й процентиль, а не сирий бал', () => {
    renderRow(tender())

    expect(screen.getByText('Пріоритет A')).toBeVisible()
    expect(screen.getByText('93-й із 100')).toBeVisible()
    expect(screen.queryByText(/0,612/)).toBeNull()
    expect(screen.queryByText(/\/ 1/)).toBeNull()
  })

  it('для процедури поза областю моделі показує пояснення замість порожнього поля', () => {
    renderRow(
      tender({
        score: null,
        score_unavailable_reason: 'outside_model_support',
        disclosure: 'voluntary',
        stratum: null,
        stratum_n: null,
        stratum_percentile: null,
        priority_band: null,
        tail_count: null,
        tail_share: null,
        top_1pct: null,
      }),
    )

    expect(screen.getByText('Поза областю застосування моделі')).toBeVisible()
    expect(screen.queryByText(/Процентиль/)).toBeNull()
  })
})
