import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { LegalContext } from './legal-context'

const money = (amount: string) => ({ amount, currency: 'UAH' })

const legal = {
  threshold: money('50000.00'),
  range: { lower: money('50000.00'), upper: money('100000.00') },
  obligation: 'report',
  obligation_label: 'Прямий договір зі звітом про договір',
  disclosure: 'mandatory' as const,
  disclosure_label: "Оприлюднення обов'язкове",
  value_to_threshold_ratio: 1.99,
  ratio_threshold: money('50000.00'),
  valid_from: '2022-10-19',
  valid_to: null,
  legal_source: 'Закон України «Про публічні закупівлі»',
  legal_article: 'ч. 1 ст. 3',
  rule_version: 'f'.repeat(64),
}

const threshold = { rule_version: 'thresholds-v1', unavailable_reason: null, value: money('50000.00') }

function valueOf(label: string): string {
  return screen.getByText(label).nextElementSibling?.textContent ?? ''
}

describe('правовий контекст', () => {
  it('показує поріг, діапазон, вимогу, режим, відношення суми, період дії й акт', () => {
    render(<LegalContext legal={legal} reason={null} threshold={threshold} />)

    expect(valueOf('Поріг діапазону')).toMatch(/^50\s000,00\sгрн$/)
    expect(valueOf('Діапазон сум')).toMatch(/^від 50\s000,00\sгрн до 100\s000,00\sгрн, верхню межу не включено$/)
    expect(valueOf('Вимога до закупівлі')).toBe('Прямий договір зі звітом про договір')
    expect(valueOf('Режим оприлюднення')).toBe("Оприлюднення обов'язкове")
    expect(valueOf('Сума відносно порога')).toMatch(/^Очікувана вартість становить 199% порога 50\s000,00\sгрн$/)
    expect(valueOf('Період дії норми')).toBe('з 19.10.2022, кінцевої дати в довіднику немає')
    expect(valueOf('Нормативний акт')).toBe('Закон України «Про публічні закупівлі», ч. 1 ст. 3')
    expect(screen.getByText(/за датою процедури/)).toBeVisible()
    expect(screen.queryByText('f'.repeat(64))).toBeNull()
  })

  it('без верхньої межі, відношення й статті не вигадує значень', () => {
    render(
      <LegalContext
        legal={{
          ...legal,
          range: { lower: money('1500000.00'), upper: null },
          value_to_threshold_ratio: null,
          ratio_threshold: null,
          valid_to: '2025-12-31',
          legal_article: null,
        }}
        reason={null}
        threshold={threshold}
      />,
    )

    expect(valueOf('Діапазон сум')).toMatch(/^від 1\s500\s000,00\sгрн, верхньої межі немає$/)
    expect(valueOf('Сума відносно порога')).toBe('Не визначено')
    expect(valueOf('Період дії норми')).toBe('з 19.10.2022 по 31.12.2025')
    expect(valueOf('Нормативний акт')).toBe('Закон України «Про публічні закупівлі»')
  })

  it('невідомий код вимоги показує як код із поясненням, а не як назву', () => {
    render(
      <LegalContext
        legal={{ ...legal, obligation: 'framework', obligation_label: 'framework' }}
        reason={null}
        threshold={threshold}
      />,
    )

    expect(screen.getByText('framework').tagName).toBe('CODE')
    expect(screen.getByText(/код довідника без назви/)).toBeVisible()
  })

  it('без норми називає причину людською мовою й застосований поріг, якщо він відомий', () => {
    render(
      <LegalContext
        legal={null}
        reason="Норми довідника застосовуються лише до процедур у гривні"
        threshold={threshold}
      />,
    )

    expect(
      screen.getByText('Норму не визначено: норми довідника застосовуються лише до процедур у гривні.'),
    ).toBeVisible()
    expect(screen.getByText(/Застосований поріг: 50\s000,00\sгрн/)).toBeVisible()
    expect(screen.queryByText('Поріг діапазону')).toBeNull()
  })

  it('без норми й без причини не вигадує її, а порожній поріг пояснює', () => {
    render(
      <LegalContext
        legal={undefined}
        reason={undefined}
        threshold={{ rule_version: 'v', unavailable_reason: 'У вікні 28.02-28.06.2022 порогів немає', value: null }}
      />,
    )

    expect(screen.getByText('Норму для цієї процедури не визначено.')).toBeVisible()
    expect(screen.getByText(/Застосований поріг: у вікні 28\.02-28\.06\.2022 порогів немає/)).toBeVisible()
  })
})
