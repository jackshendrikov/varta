import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ReferenceBadge } from './reference-badge'
import { formatPercent, formatScore } from './format'

const base = {
  score: '0.500000000',
  score_unavailable_reason: null,
  tail_count: 3,
  tail_share: 0.01,
  top_1pct: false,
  reference_n: 300,
  stratum: 'A:50k_100k',
  stratum_n: 1200,
  stratum_percentile: 0.874,
  priority_band: 'B' as const,
}

describe('позначка пріоритету', () => {
  it('показує причину, а не нуль, коли бала немає', () => {
    render(
      <ReferenceBadge
        tender={{
          ...base,
          score: null,
          score_unavailable_reason: 'insufficient_inputs',
          tail_count: null,
          tail_share: null,
          top_1pct: null,
        }}
      />,
    )
    expect(screen.getByText('Не оцінено')).toBeVisible()
    expect(screen.getByText('Недостатньо вхідних даних для оцінки')).toBeVisible()
    expect(screen.queryByText(/Бал пріоритету/)).not.toBeInTheDocument()
  })

  it('показує групу й місце серед схожих за сумою замість бала «X / 1»', () => {
    render(<ReferenceBadge tender={base} />)
    expect(screen.getByText('Пріоритет B')).toBeVisible()
    expect(screen.getByText('Вище, ніж у 87% процедур близької суми')).toBeVisible()
    expect(screen.getByText(/закупівлі без відкритого змагання, 50-100 тис\. грн \(1\s200 процедур\)/)).toBeVisible()
    expect(screen.queryByText(/\/ 1/)).not.toBeInTheDocument()
    expect(screen.queryByText('0,500')).not.toBeInTheDocument()
  })

  it('розрізняє групи не лише кольором: у кожній є літера', () => {
    const { rerender } = render(<ReferenceBadge tender={{ ...base, priority_band: 'A' }} />)
    expect(screen.getByText('Пріоритет A')).toBeVisible()
    rerender(<ReferenceBadge tender={{ ...base, priority_band: 'C' }} />)
    expect(screen.getByText('Пріоритет C')).toBeVisible()
  })

  it('кожній групі відповідає власний рівень кольору, а найвищі 1% позначені червоним', () => {
    const { rerender } = render(<ReferenceBadge tender={{ ...base, priority_band: 'A' }} />)
    expect(screen.getByText('Пріоритет A')).toHaveClass('risk-high')
    rerender(<ReferenceBadge tender={{ ...base, priority_band: 'B' }} />)
    expect(screen.getByText('Пріоритет B')).toHaveClass('risk-medium')
    rerender(<ReferenceBadge tender={{ ...base, priority_band: 'C' }} />)
    expect(screen.getByText('Пріоритет C')).toHaveClass('risk-low')
    rerender(<ReferenceBadge tender={{ ...base, top_1pct: true }} />)
    expect(screen.getByText('Верхній 1% серед схожих за сумою')).toHaveClass('risk-critical')
  })

  it('не вживає службових слів у підписах позначки', () => {
    render(<ReferenceBadge tender={{ ...base, top_1pct: true }} detailed />)
    expect(screen.queryByText(/страт|процентиль/i)).not.toBeInTheDocument()
  })

  it('на кордонах процентиля не обіцяє «вище, ніж у 100%» і не читається як останнє місце', () => {
    const { rerender } = render(<ReferenceBadge tender={{ ...base, stratum_percentile: 1 }} />)
    expect(screen.getByText('Вище, ніж у 99% і більше процедур близької суми')).toBeVisible()
    rerender(<ReferenceBadge tender={{ ...base, stratum_percentile: 0.999 }} />)
    expect(screen.getByText('Вище, ніж у 99% процедур близької суми')).toBeVisible()
    rerender(<ReferenceBadge tender={{ ...base, stratum_percentile: 0 }} />)
    expect(screen.getByText('Вище, ніж у 0% процедур близької суми')).toBeVisible()
    expect(screen.queryByText(/із 100/)).toBeNull()
  })

  it('підказка процентиля називає страту в читабельній формі', () => {
    render(<ReferenceBadge tender={base} />)
    expect(screen.getByText(/процедур близької суми/)).toHaveAttribute(
      'title',
      'закупівлі без відкритого змагання, 50-100 тис. грн',
    )
  })

  it('без групи не вигадує її, а процентиль показує', () => {
    render(<ReferenceBadge tender={{ ...base, priority_band: null }} />)
    expect(screen.getByText('Група пріоритету не визначена')).toBeVisible()
    expect(screen.queryByText(/^Пріоритет [ABC]$/)).not.toBeInTheDocument()
    expect(screen.getByText('Вище, ніж у 87% процедур близької суми')).toBeVisible()
  })

  it('без страти й процентиля повертається до позиції в усій сукупності', () => {
    render(
      <ReferenceBadge
        tender={{
          ...base,
          stratum: null,
          stratum_n: null,
          stratum_percentile: null,
          priority_band: null,
          tail_share: 0.25,
          tail_count: 75,
        }}
      />,
    )
    expect(screen.getByText('Верхні 25%')).toBeVisible()
    expect(screen.getByText('75 з 300 оцінених мають такий самий або вищий бал')).toBeVisible()
    expect(screen.queryByText(/Страта:/)).not.toBeInTheDocument()
  })

  it('у публікації без страт не пише про невизначену групу, а лишає позицію в сукупності', () => {
    render(
      <ReferenceBadge
        stratified={false}
        tender={{
          ...base,
          stratum: null,
          stratum_n: null,
          stratum_percentile: null,
          priority_band: null,
          tail_share: 0.25,
          tail_count: 75,
        }}
      />,
    )
    expect(screen.queryByText('Група пріоритету не визначена')).not.toBeInTheDocument()
    expect(screen.queryByText(/процедур близької суми/)).not.toBeInTheDocument()
    expect(screen.getByText('Верхні 25%')).toBeVisible()
  })

  it('позначає верхній 1% у страті', () => {
    render(<ReferenceBadge tender={{ ...base, top_1pct: true }} />)
    expect(screen.getByText('Верхній 1% серед схожих за сумою')).toBeVisible()
  })

  it('сирий бал лише в деталях і з поясненням, що це не ймовірність', () => {
    const { rerender } = render(<ReferenceBadge tender={base} />)
    expect(screen.queryByText(/Бал моделі/)).not.toBeInTheDocument()
    rerender(<ReferenceBadge tender={base} detailed />)
    expect(screen.getByText(/Бал моделі/)).toHaveTextContent('0,500')
    expect(screen.getByText(/Бал моделі/)).toHaveTextContent('не ймовірність порушення')
  })

  it('пояснює стан поза областю моделі окремим блоком, а не порожнім полем', () => {
    render(
      <ReferenceBadge
        tender={{
          ...base,
          score: null,
          score_unavailable_reason: 'outside_model_support',
          stratum: null,
          stratum_n: null,
          stratum_percentile: null,
          priority_band: null,
          tail_count: null,
          tail_share: null,
          top_1pct: null,
        }}
      />,
    )
    expect(screen.getByText('Поза областю застосування моделі')).toBeVisible()
    expect(
      screen.getByText(/обов’язковим розкриттям у гривні із сумою приблизно від 99,5 тис. до 105 млн грн/),
    ).toBeVisible()
    expect(screen.getByText(/черга за предметними індикаторами/)).toBeVisible()
    expect(screen.queryByText(/сигнал/)).not.toBeInTheDocument()
    expect(screen.queryByText('Не оцінено')).not.toBeInTheDocument()
    expect(screen.queryByText(/Процентиль/)).not.toBeInTheDocument()
  })

  it('невідому причину відсутності бала лишає наявним текстом', () => {
    render(<ReferenceBadge tender={{ ...base, score: null, score_unavailable_reason: null }} />)
    expect(screen.getByText('Не оцінено')).toBeVisible()
    expect(screen.getByText('Причина відсутності оцінки невідома')).toBeVisible()
  })

  it('не називає ймовірністю жодну позначку пріоритету', () => {
    render(<ReferenceBadge tender={base} />)
    expect(screen.queryByText(/ймовірн/i)).not.toBeInTheDocument()
  })
})

describe('форматування бала й частки', () => {
  it('скорочує бал до трьох знаків для показу', () => {
    expect(formatScore('0.123456789')).toBe('0,123')
  })

  it('не округлює дуже малу частку до нуля', () => {
    expect(formatPercent(0.00001)).toBe('менше 0,01%')
    expect(formatPercent(0.0104)).toBe('1,04%')
    expect(formatPercent(0.5)).toBe('50%')
  })
})
