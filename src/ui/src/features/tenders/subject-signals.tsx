import type { ReactNode } from 'react'
import type { components } from '@/lib/api/schema'
import { cn } from '@/lib/utils'
import { formatPercent } from './format'
import './risk-tone'

type Signals = components['schemas']['SubjectSignals']

const NO_DATA = 'Немає даних'
const DETECTED = 'Виявлено'
const NOT_RECORDED = 'Не зафіксовано'

// Нуль для прапорця не вважається «спостереженням»: окремо «Не зафіксовано» і окремо «Немає даних».
function flagStatus(value: boolean | null | undefined): string {
  if (value === null || value === undefined) return NO_DATA
  return value ? DETECTED : NOT_RECORDED
}

// Індекс концентрації показуємо з трьома знаками; ненульове значення не округлюється до нуля.
function formatRatio(value: number): string {
  if (value > 0 && value < 0.001) return 'менше 0,001'
  return value.toLocaleString('uk-UA', { maximumFractionDigits: 3 })
}

function Row({ label, hint, children }: { label: string; hint: string; children: ReactNode }) {
  return (
    <div className="space-y-0.5">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className={cn('font-semibold', children === DETECTED && 'risk-text-up')}>{children}</dd>
      <dd className="text-xs font-normal leading-5 text-muted-foreground">{hint}</dd>
    </div>
  )
}

/**
 * Предметні індикатори процедури: описові ознаки з опублікованих даних, не валідований бал.
 * Відсутнє значення показується як «Немає даних», а відсутність прапорця як «Не зафіксовано».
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
        {primary ? 'Модельного бала для цієї процедури немає, тож її описують лише предметні індикатори. ' : ''}
        Індикатори описують процедуру й самі по собі не доводять порушення.
        {primary ? '' : ' Їхній вплив на бал, якщо він є, показано в поясненні бала.'}
      </p>
      {!signals ? (
        <p className="text-sm text-muted-foreground">Предметних індикаторів для цієї процедури в даних немає.</p>
      ) : (
        <dl className="grid gap-4 text-sm sm:grid-cols-2">
          <Row
            label="Сума біля порога"
            hint={
              'Чи лежить очікувана вартість у вузькій смузі нижче порога, ' +
              'після якого закупівля мала б проводитися відкритіше.'
            }
          >
            {flagStatus(signals.threshold_band)}
          </Row>
          <Row
            label="Серія перетинає поріг"
            hint={
              'Чи перевищує поріг сума закупівель замовника в одного постачальника за 30 днів, ' +
              'хоча кожна окремо його не перевищує.'
            }
          >
            {flagStatus(signals.series_sum_crosses_threshold)}
          </Row>
          <Row
            label="Частка найбільшого постачальника"
            hint="Яку частку закупівель замовника отримав його найбільший постачальник за період до процедури."
          >
            {signals.top_supplier_share_window == null ? NO_DATA : formatPercent(signals.top_supplier_share_window)}
          </Row>
          <Row
            label="Індекс концентрації постачальників"
            hint="Від 0 до 1: чим ближче до 1, тим більше закупівель дістається небагатьом постачальникам."
          >
            {signals.buyer_hhi_window == null ? NO_DATA : formatRatio(signals.buyer_hhi_window)}
          </Row>
          <Row
            label="Перша спільна закупівля"
            hint="Виявлено означає, що в наших даних замовник і постачальник раніше разом не працювали."
          >
            {flagStatus(signals.pair_first_time)}
          </Row>
        </dl>
      )}
    </div>
  )
}
