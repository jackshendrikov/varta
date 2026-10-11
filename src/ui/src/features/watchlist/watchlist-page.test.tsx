import { render, screen } from '@testing-library/react'
import { QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'
import { createQueryClient } from '@/lib/query'
import { json, requestOf } from '@/test/api-stub'
import { WatchlistPage } from './watchlist-page'

afterEach(() => vi.unstubAllGlobals())

it('порожній типовий список не означає відсутності спрацювань рівня I-3', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = new URL(requestOf(input, init).url).pathname
      if (path.endsWith('/filters'))
        return json({
          data: { dimensions: [], supported_filters: {}, supported_sorts: {} },
          meta: {},
        })
      return json({
        items: [],
        has_more: false,
        next_cursor: null,
        dataset_id: 'dataset-1',
        watchlist: { dataset_id: 'dataset-1', watchlist_id: 'b'.repeat(64), rules_version: 'rules_v1' },
        meta: {
          dataset_id: 'dataset-1',
          model_id: 'model-1',
          model_artifact_sha256: 'a'.repeat(64),
          reference_id: 'reference-1',
          reference_n: 1000,
          built_at: '2026-10-01T00:00:00Z',
          period: { from: '2022-10-19', to: '2025-12-31', timezone: 'Europe/Kyiv', date_field: 'regime_date' },
          source_time: { observed_at: null, as_of: null, source: null, unknown_reason: 'unavailable' },
          coverage: { observed: 1000, eligible: 1000, unit: 'procedures', status: 'complete', reason: null },
          demo: false,
        },
      })
    }),
  )
  render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter>
        <WatchlistPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )

  expect(await screen.findByRole('heading', { name: 'У типовому списку поки немає процедур' })).toBeVisible()
  expect(screen.getByText(/У типовому списку немає процедур рівнів I-1 та I-2/)).toBeVisible()
  expect(screen.getByText(/Оберіть рівень I-3 у фільтрі/)).toBeVisible()
  expect(screen.queryByText(/Жодне правило не спрацювало/)).toBeNull()
})
