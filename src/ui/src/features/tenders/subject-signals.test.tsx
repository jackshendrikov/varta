import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { SubjectSignals } from './subject-signals'

const full = {
  threshold_band: true,
  series_sum_crosses_threshold: false,
  buyer_hhi_window: 0.1234,
  top_supplier_share_window: 0.45,
  pair_first_time: true,
}

function valueOf(label: string): string {
  const term = screen.getByText(label)
  return term.nextElementSibling?.textContent ?? ''
}

describe('предметні сигнали', () => {
  it('показує кожен сигнал читабельним текстом', () => {
    render(<SubjectSignals signals={full} />)

    expect(valueOf('Сума біля порога')).toBe('У смузі біля порога')
    expect(valueOf('Серія перетинає поріг')).toBe('Ні')
    expect(valueOf('Частка топ-постачальника')).toBe('45%')
    expect(valueOf('Концентрація постачальників (HHI)')).toBe('0,123')
    expect(valueOf('Перша взаємодія пари')).toBe('Так')
  })

  it('null означає «Немає даних», а не нуль чи «Ні»', () => {
    render(
      <SubjectSignals
        signals={{
          threshold_band: null,
          series_sum_crosses_threshold: null,
          buyer_hhi_window: null,
          top_supplier_share_window: null,
          pair_first_time: null,
        }}
      />,
    )

    for (const label of [
      'Сума біля порога',
      'Серія перетинає поріг',
      'Частка топ-постачальника',
      'Концентрація постачальників (HHI)',
      'Перша взаємодія пари',
    ]) {
      expect(valueOf(label)).toBe('Немає даних')
    }
  })

  it('не плутає нульові значення з відсутніми', () => {
    render(<SubjectSignals signals={{ ...full, buyer_hhi_window: 0, top_supplier_share_window: 0 }} />)

    expect(valueOf('Частка топ-постачальника')).toBe('0%')
    expect(valueOf('Концентрація постачальників (HHI)')).toBe('0')
  })

  it('пропущені в обʼєкті поля читає як відсутні', () => {
    render(<SubjectSignals signals={{ threshold_band: false }} />)

    expect(valueOf('Сума біля порога')).toBe('Поза смугою біля порога')
    expect(valueOf('Перша взаємодія пари')).toBe('Немає даних')
  })

  it('без обʼєкта сигналів пояснює відсутність одним рядком', () => {
    render(<SubjectSignals signals={null} />)

    expect(screen.getByText(/сигналів для цієї процедури в даних немає/)).toBeVisible()
    expect(screen.queryByRole('term')).toBeNull()
  })

  it('завжди каже, що сигнали описові, а не валідований бал', () => {
    render(<SubjectSignals signals={full} />)

    expect(screen.getByText(/не є валідованим балом і не доводять порушення/)).toBeVisible()
    expect(screen.queryByText(/Модельного бала для цієї процедури немає/)).toBeNull()
  })

  it('для процедури без модельного бала називає сигнали єдиним, що є', () => {
    const { container } = render(<SubjectSignals signals={full} primary />)

    expect(within(container).getByText(/Модельного бала для цієї процедури немає/)).toBeVisible()
  })
})
