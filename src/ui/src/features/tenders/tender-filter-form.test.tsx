import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { defaultTenderFilters } from './filters'
import { TenderFilterForm } from './tender-filter-form'

const coverage = { observed: 1, eligible: 1, unit: 'dictionary_entries', status: 'complete', reason: null }
function setup() {
  const client = createQueryClient()
  client.setQueryData(['filters', 'dictionary'], {
    data: {
      dimensions: [
        {
          id: 'region',
          values: [
            { value: '0', label: '000000', coverage: { ...coverage, observed: 0 } },
            { value: 'kyiv', label: 'Київська область', coverage },
          ],
        },
        {
          id: 'indicator',
          values: [
            {
              value: 'amount_to_threshold_ratio',
              label: 'Відношення очікуваної вартості до застосовного порога.',
              coverage,
            },
            { value: 'context_not_enriched', label: 'Рядок не збагачений через API.', coverage },
          ],
        },
        {
          id: 'binary_indicator',
          values: [{ value: 'context_not_enriched', label: 'Рядок не збагачений через API.', coverage }],
        },
      ],
    },
  })
  const onApply = vi.fn()
  render(
    <QueryClientProvider client={client}>
      <TenderFilterForm filters={defaultTenderFilters} onApply={onApply} />
    </QueryClientProvider>,
  )
  return { user: userEvent.setup(), onApply }
}

describe('вибір довідників і станів індикаторів', () => {
  it('приховує невідомі регіони й дозволяє знайти назву', async () => {
    const { user, onApply } = setup()
    await user.click(screen.getByLabelText('Регіон'))
    const dialog = screen.getByRole('dialog', { name: 'Регіон' })
    expect(within(dialog).queryByText('000000')).not.toBeInTheDocument()
    await user.type(within(dialog).getByRole('searchbox'), 'Київ')
    await user.click(within(dialog).getByRole('button', { name: 'Київська область' }))
    await user.click(screen.getByRole('button', { name: 'Застосувати' }))
    expect(onApply).toHaveBeenCalledWith(expect.objectContaining({ region: 'kyiv' }))
  })

  it('пояснює неактивний стан і пропонує правила лише для бінарних індикаторів', async () => {
    const { user, onApply } = setup()
    expect(screen.getByLabelText('Стан індикатора')).toBeDisabled()
    expect(screen.getByText('Спочатку оберіть індикатор вище')).toBeInTheDocument()
    await user.click(screen.getByLabelText('Індикатор'))
    await user.click(screen.getByRole('button', { name: /Відсутні додаткові дані Prozorro/ }))
    await user.click(screen.getByLabelText('Стан індикатора'))
    await user.click(screen.getByRole('option', { name: 'Сигнал за правилом' }))
    await user.click(screen.getByLabelText('Індикатор'))
    await user.click(screen.getByRole('button', { name: /Сума відносно порога/ }))
    await user.click(screen.getByLabelText('Стан індикатора'))
    expect(screen.queryByRole('option', { name: 'Сигнал за правилом' })).not.toBeInTheDocument()
    await user.keyboard('{Escape}')
    await user.click(screen.getByRole('button', { name: 'Застосувати' }))
    expect(onApply).toHaveBeenCalledWith(
      expect.objectContaining({ indicator: 'amount_to_threshold_ratio', indicatorState: '' }),
    )
  })
})
