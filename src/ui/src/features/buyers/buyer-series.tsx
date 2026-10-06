import { useState } from 'react'
import { useSearchParams } from 'react-router'
import { Button } from '@/components/ui/button'
import { EmptyState, LoadingState } from '@/components/states'
import { formatCount, formatDate, formatMoney } from '@/lib/format'
import type { components } from '@/lib/api/schema'
import { ListError } from './list-error'
import { LoadMore } from './load-more'
import { SERIES_WINDOW_OPTIONS } from './labels'
import { SeriesMembers } from './series-members'
import { useBuyerSeries, type SeriesViewDays } from './use-buyers'

type Series = components['schemas']['Series']

const VIEW_DAYS: SeriesViewDays[] = [30, 90, 365]

/**
 * Серії замовника; вікно перегляду — у URL. Фокусні дати рахуються до кінця
 * опублікованого періоду, а не до сьогодні, тож його названо в тексті.
 */
export function BuyerSeries({
  buyerId,
  datasetId,
  cpv,
  periodTo,
}: {
  buyerId: string
  datasetId: string
  cpv: string | null
  periodTo: string
}) {
  const [params, setParams] = useSearchParams()
  const viewDays = parseViewDays(params.get('days'))
  const list = useBuyerSeries(buyerId, datasetId, viewDays, cpv)
  const [openId, setOpenId] = useState<string | null>(null)

  function selectWindow(days: SeriesViewDays) {
    setParams(
      (current) => {
        const copy = new URLSearchParams(current)
        copy.set('days', String(days))
        return copy
      },
      { replace: true },
    )
  }

  return (
    <section aria-labelledby="series-title" className="space-y-4">
      <h2 id="series-title" className="text-lg font-semibold">
        Серії
      </h2>
      <p className="text-sm text-muted-foreground">
        Фокусні дати до {formatDate(periodTo)}. Вікно {viewDays} днів обмежує
        перегляд, а не визначення серії. Сума серії не означає порушення.
      </p>
      <div
        role="group"
        aria-label="Вікно перегляду серій"
        className="flex gap-2"
      >
        {SERIES_WINDOW_OPTIONS.map((option) => (
          <Button
            key={option.value}
            type="button"
            variant="outline"
            aria-pressed={viewDays === option.value}
            onClick={() => selectWindow(option.value)}
          >
            {option.label}
          </Button>
        ))}
      </div>

      {list.isPending && <LoadingState />}

      {list.isError && list.items.length === 0 && (
        <ListError
          error={list.error}
          datasetChanged={list.datasetChanged}
          onRetry={() => void list.refetch()}
          onRestart={list.restart}
        />
      )}

      {list.isSuccess && list.items.length === 0 && (
        <EmptyState description="Для цього вікна серій не знайдено." />
      )}

      {list.items.length > 0 && (
        <>
          {list.isError && (
            <ListError
              error={list.error}
              datasetChanged={list.datasetChanged}
              onRetry={() => void list.refetch()}
              onRestart={list.restart}
            />
          )}
          <div
            role="region"
            tabIndex={0}
            aria-label="Серії замовника"
            className="overflow-x-auto"
          >
            <table aria-label="Серії замовника" className="w-full text-sm">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th scope="col" className="py-2 pr-4">
                    Серія
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Постачальник
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    CPV
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Вікно
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Процедур
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Сума
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Поріг
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Склад
                  </th>
                </tr>
              </thead>
              <tbody>
                {list.items.map((item) => (
                  <SeriesRow
                    key={item.id}
                    item={item}
                    open={openId === item.id}
                    onToggle={() =>
                      setOpenId(openId === item.id ? null : item.id)
                    }
                    datasetId={datasetId}
                  />
                ))}
              </tbody>
            </table>
          </div>
          <LoadMore
            visible={list.hasNextPage}
            count={list.items.length}
            busy={list.isFetchingNextPage}
            onClick={() => void list.fetchNextPage()}
          />
        </>
      )}
    </section>
  )
}

function SeriesRow({
  item,
  open,
  onToggle,
  datasetId,
}: {
  item: Series
  open: boolean
  onToggle: () => void
  datasetId: string
}) {
  // Нульове покриття означає, що атрибуцію постачальника не визначено.
  const attributed = item.coverage.observed > 0
  return (
    <>
      <tr className="border-t">
        <th scope="row" className="py-2 pr-4 text-left font-normal">
          <span className="font-mono text-xs">{item.id.slice(0, 8)}</span>
          <span className="block text-xs text-muted-foreground">
            {formatDate(item.focal_date)}
          </span>
        </th>
        <td className="py-2 pr-4">
          <span className="font-mono text-xs">
            {item.supplier_id_hash.slice(0, 8)}
          </span>
          {!attributed && (
            <span className="block text-xs text-muted-foreground">
              Атрибуцію не визначено
            </span>
          )}
        </td>
        <td className="py-2 pr-4">{item.cpv}</td>
        <td className="py-2 pr-4">
          {formatDate(item.window_start)} – {formatDate(item.focal_date)}
        </td>
        <td className="py-2 pr-4">{formatCount(item.n_members)}</td>
        <td className="py-2 pr-4">{formatMoney(item.amount)}</td>
        <td className="py-2 pr-4">
          {item.crosses_threshold === null
            ? 'Невідомо'
            : item.crosses_threshold
              ? 'Перетинає'
              : 'Не перетинає'}
        </td>
        <td className="py-2 pr-4">
          <button
            type="button"
            aria-expanded={open}
            aria-label={`Члени серії ${item.cpv}, фокусна дата ${formatDate(item.focal_date)}`}
            onClick={onToggle}
            className="text-primary underline-offset-4 hover:underline"
          >
            Члени серії
          </button>
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={8} className="pb-4">
            <SeriesMembers seriesId={item.id} datasetId={datasetId} />
          </td>
        </tr>
      )}
    </>
  )
}

function parseViewDays(value: string | null): SeriesViewDays {
  const days = Number(value)
  return VIEW_DAYS.find((option) => option === days) ?? 365
}
