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

describe('предметні індикатори', () => {
  it('показує кожен індикатор читабельним текстом', () => {
    render(<SubjectSignals signals={full} />)

    expect(valueOf('Сума біля порога')).toBe('Виявлено')
    expect(valueOf('Серія перетинає поріг')).toBe('Не зафіксовано')
    expect(valueOf('Частка найбільшого постачальника')).toBe('45%')
    expect(valueOf('Індекс концентрації постачальників')).toBe('0,123')
    expect(valueOf('Перша спільна закупівля')).toBe('Виявлено')
  })

  it('нуль для прапорця читається як «Не зафіксовано», а не «Спостережено»', () => {
    render(<SubjectSignals signals={{ ...full, threshold_band: false, pair_first_time: false }} />)

    expect(valueOf('Сума біля порога')).toBe('Не зафіксовано')
    expect(valueOf('Перша спільна закупівля')).toBe('Не зафіксовано')
    expect(screen.queryByText(/Спостережено/)).toBeNull()
  })

  it('null означає «Немає даних», а не нуль чи «Не зафіксовано»', () => {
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
      'Частка найбільшого постачальника',
      'Індекс концентрації постачальників',
      'Перша спільна закупівля',
    ]) {
      expect(valueOf(label)).toBe('Немає даних')
    }
  })

  it('не плутає нульові значення з відсутніми', () => {
    render(<SubjectSignals signals={{ ...full, buyer_hhi_window: 0, top_supplier_share_window: 0 }} />)

    expect(valueOf('Частка найбільшого постачальника')).toBe('0%')
    expect(valueOf('Індекс концентрації постачальників')).toBe('0')
  })

  it('пропущені в обʼєкті поля читає як відсутні', () => {
    render(<SubjectSignals signals={{ threshold_band: false }} />)

    expect(valueOf('Сума біля порога')).toBe('Не зафіксовано')
    expect(valueOf('Перша спільна закупівля')).toBe('Немає даних')
  })

  it('без обʼєкта індикаторів пояснює відсутність одним рядком', () => {
    render(<SubjectSignals signals={null} />)

    expect(screen.getByText('Предметних індикаторів для цієї процедури в даних немає.')).toBeVisible()
    expect(screen.queryByRole('term')).toBeNull()
  })

  it('завжди каже, що індикатори описові й не доводять порушення, і не вживає слова «сигнал»', () => {
    const { container } = render(<SubjectSignals signals={full} />)

    expect(screen.getByText(/Індикатори описують процедуру й самі по собі не доводять порушення/)).toBeVisible()
    expect(container.textContent).not.toMatch(/сигнал|HHI/i)
    expect(screen.queryByText(/Модельного бала для цієї процедури немає/)).toBeNull()
  })

  it('для процедури без модельного бала називає індикатори єдиним, що є', () => {
    const { container } = render(<SubjectSignals signals={full} primary />)

    expect(within(container).getByText(/Модельного бала для цієї процедури немає/)).toBeVisible()
  })
})
