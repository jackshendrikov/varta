import { render, screen } from '@testing-library/react'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { filtersQuery } from './dictionary'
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

const coverage = { observed: 1, eligible: 1, unit: 'dictionary_entries', status: 'complete', reason: null }

function renderRow(value: TenderSummary) {
  const client = createQueryClient()
  // Довідник уже в кеші, як після першого відкриття стрічки.
  client.setQueryData(filtersQuery.queryKey, {
    data: {
      dimensions: [
        { id: 'cpv', label: 'CPV', values: [{ value: '09130', label: 'Нафта і дистиляти', coverage }] },
        { id: 'region', label: 'Регіон', values: [{ value: 'Одеська область', label: 'Одеська область', coverage }] },
      ],
      supported_filters: {},
      supported_sorts: {},
    },
  })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <TenderRow tender={value} onOpen={vi.fn()} />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('рядок стрічки', () => {
  it('показує групу й процентиль, а не сирий бал', () => {
    renderRow(tender())

    expect(screen.getByText('Пріоритет A')).toBeVisible()
    expect(screen.getByText('Вище, ніж у 93% процедур близької суми')).toBeVisible()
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

  it('без назви в даних заголовком є код закупівлі, а назва CPV і регіон стоять під ним', () => {
    renderRow(tender({ title: null, region: 'Одеська область' }))

    expect(screen.getByRole('link', { name: 'SYNTH-1' })).toBeVisible()
    expect(screen.getByText('Нафта і дистиляти · 01.03.2025')).toBeVisible()
    expect(screen.getByText(/Одеська область/)).toBeVisible()
    expect(screen.getByRole('button', { name: 'Деталі: SYNTH-1' })).toBeVisible()
  })

  it('без назви коду в словнику підрядок показує сам код CPV, а службовий регіон не виводить', () => {
    renderRow(tender({ title: null, cpv: '99999', region: '0000000' }))

    expect(screen.getByRole('link', { name: 'SYNTH-1' })).toBeVisible()
    expect(screen.getByText('CPV 99999 · 01.03.2025')).toBeVisible()
    expect(screen.queryByText(/0000000/)).toBeNull()
  })
})
