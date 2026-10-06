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
    expect(
      screen.getByText('Недостатньо вхідних даних для оцінки'),
    ).toBeVisible()
    expect(screen.queryByText(/Бал пріоритету/)).not.toBeInTheDocument()
  })

  it('позначає верхній 1% окремо від інших рівнів', () => {
    render(<ReferenceBadge tender={{ ...base, top_1pct: true }} />)
    expect(screen.getByText('Верхній 1%')).toBeVisible()
    expect(
      screen.getByText('3 з 300 оцінених мають такий самий або вищий бал'),
    ).toBeVisible()
  })

  it('показує частку, а не ймовірність порушення', () => {
    render(
      <ReferenceBadge tender={{ ...base, tail_share: 0.25, tail_count: 75 }} />,
    )
    expect(screen.getByText('Верхні 25%')).toBeVisible()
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
