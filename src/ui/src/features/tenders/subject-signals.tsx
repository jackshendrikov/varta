import type { ReactNode } from 'react'
import type { components } from '@/lib/api/schema'
import { formatPercent } from './format'

type Signals = components['schemas']['SubjectSignals']

const NO_DATA = 'Немає даних'

function yesNo(value: boolean | null | undefined, yes: string, no: string): string {
  if (value === null || value === undefined) return NO_DATA
  return value ? yes : no
}

// HHI показуємо з трьома знаками; ненульове значення не округлюється до нуля.
function formatRatio(value: number): string {
  if (value > 0 && value < 0.001) return 'менше 0,001'
  return value.toLocaleString('uk-UA', { maximumFractionDigits: 3 })
}

function Row({ label, hint, children }: { label: string; hint: string; children: ReactNode }) {
  return (
    <div className="space-y-0.5">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-semibold">{children}</dd>
      <dd className="text-xs font-normal leading-5 text-muted-foreground">{hint}</dd>
    </div>
  )
}

/**
 * Предметні сигнали процедури: описові ознаки з опублікованих даних, не валідований бал.
 * Відсутнє значення показується як «Немає даних», а не нулем.
 */
export function SubjectSignals({
  signals,
  primary = false,
}: {
  signals: Signals | null | undefined
  primary?: boolean
}) {
  return (
    <div className="space-y-4">
      <p className="text-xs leading-6 text-muted-foreground">
        {primary ? 'Модельного бала для цієї процедури немає, тому предметні сигнали — єдине, що можна показати. ' : ''}
        Сигнали описові: вони не є валідованим балом і не доводять порушення.
      </p>
      {!signals ? (
        <p className="text-sm text-muted-foreground">Предметних сигналів для цієї процедури в даних немає.</p>
      ) : (
        <dl className="grid gap-4 text-sm sm:grid-cols-2">
          <Row label="Сума біля порога" hint="Очікувана вартість лежить у вузькій смузі біля значущого порога.">
            {yesNo(signals.threshold_band, 'У смузі біля порога', 'Поза смугою біля порога')}
          </Row>
          <Row
            label="Серія перетинає поріг"
            hint="Сума серії закупівель замовника в одного постачальника за 30 днів перевищує поріг."
          >
            {yesNo(signals.series_sum_crosses_threshold, 'Так', 'Ні')}
          </Row>
          <Row
            label="Частка топ-постачальника"
            hint="Частка найбільшого постачальника замовника у вікні спостереження."
          >
            {signals.top_supplier_share_window == null ? NO_DATA : formatPercent(signals.top_supplier_share_window)}
          </Row>
          <Row label="Концентрація постачальників (HHI)" hint="Від 0 до 1: чим ближче до 1, тим менше постачальників.">
            {signals.buyer_hhi_window == null ? NO_DATA : formatRatio(signals.buyer_hhi_window)}
          </Row>
          <Row label="Перша взаємодія пари" hint="У наявних даних замовник і постачальник раніше не взаємодіяли.">
            {yesNo(signals.pair_first_time, 'Так', 'Ні')}
          </Row>
        </dl>
      )}
    </div>
  )
}
