import { AlertTriangle } from 'lucide-react'
import type { components } from '@/lib/api/schema'
import { formatLogOdds, isAdditive, linkReproducesScore, sortByImpact } from './contributions'
import { describeFactorValue, FACTOR_HELP } from '@/features/tenders/factor-help'
import { INDICATOR_LABELS } from '@/features/tenders/indicator-labels'
import '@/features/tenders/risk-tone'
import { cn } from '@/lib/utils'

type Explanation = components['schemas']['Explanation']
type Contribution = components['schemas']['Contribution']

const score = new Intl.NumberFormat('uk-UA', {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
})

/** Розклад балу за факторами: графік лише наочний, таблиця несе ту саму інформацію для читачів з екранним доступом. */
export function ExplanationChart({ explanation }: { explanation: Explanation }) {
  const items = sortByImpact(explanation.contributions)
  const maxAbs = Math.max(...items.map(({ contribution }) => Math.abs(contribution)), 0)
  const consistent = isAdditive(explanation) && linkReproducesScore(explanation.raw_score, explanation.score)

  return (
    <div className="space-y-5">
      <p className="text-sm leading-7 text-muted-foreground">
        Нижче наведено фактори, які найбільше вплинули на бал. Помаранчеві смуги підвищують бал, тобто роблять процедуру
        більш схожою на випадки з порушеннями, зелені знижують. Довжина смуги показує силу впливу, а не ймовірність
        порушення.
      </p>
      <details className="rounded-lg border border-border bg-muted/40 px-4 text-sm">
        <summary className="min-h-11 py-3 font-medium">Технічний розрахунок бала</summary>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 pb-4 text-sm">
          <dt className="text-muted-foreground">Стартове значення моделі</dt>
          <dd className="tabular-nums">{formatLogOdds(explanation.base_value)}</dd>
          <dt className="text-muted-foreground">Підсумок після врахування факторів</dt>
          <dd className="tabular-nums">{formatLogOdds(explanation.raw_score)}</dd>
          <dt className="text-muted-foreground">Бал моделі</dt>
          <dd className="font-semibold tabular-nums">{score.format(Number(explanation.score))}</dd>
        </dl>
        <p className="pb-4 text-xs leading-6 text-muted-foreground">
          Модель складає бал зі стартового значення та внесків факторів у своїй внутрішній шкалі, а потім перетворює
          підсумок на число від 0 до 1. Це число показує схожість на випадки з порушеннями й не є ймовірністю.
        </p>
      </details>

      {!consistent && (
        <div
          role="alert"
          aria-label="Пояснення не відтворює бал"
          className="flex gap-3 rounded-xl border border-attention/30 bg-attention-soft p-4 text-sm leading-6"
        >
          <AlertTriangle aria-hidden="true" className="mt-1 size-4 shrink-0 text-attention" />
          <p>Пояснення не відтворює бал. Внески не показуються як причини, доки розбіжність не перевірено.</p>
        </div>
      )}

      {consistent && (
        <div className="space-y-3 rounded-xl border border-border p-4">
          <p aria-hidden="true" className="flex justify-between text-xs text-muted-foreground">
            <span>← знижує бал</span>
            <span>підвищує бал →</span>
          </p>
          <ul aria-label="Найвпливовіші фактори" className="space-y-4">
            {items.slice(0, 6).map((item) => {
              const width = maxAbs === 0 ? 0 : (Math.abs(item.contribution) / maxAbs) * 50
              const positive = item.contribution >= 0
              return (
                <li key={item.feature} className="space-y-2">
                  <div className="flex items-start justify-between gap-3 text-xs">
                    <span className="font-medium leading-5">{INDICATOR_LABELS[item.feature] ?? item.label}</span>
                    <span className={`shrink-0 tabular-nums ${positive ? 'risk-text-up' : 'risk-text-down'}`}>
                      {formatLogOdds(item.contribution)}
                    </span>
                  </div>
                  <div aria-hidden="true" className="relative h-2.5 rounded-full bg-muted">
                    <span className="absolute left-1/2 top-0 h-full w-px bg-border" />
                    <span
                      className={`absolute top-0 h-full rounded-full ${positive ? 'risk-bar-up' : 'risk-bar-down'}`}
                      style={positive ? { left: '50%', width: `${width}%` } : { right: '50%', width: `${width}%` }}
                    />
                  </div>
                </li>
              )
            })}
          </ul>
        </div>
      )}

      {consistent && (
        <div role="region" tabIndex={0} aria-label="Внески факторів у бал" className="table-frame">
          <table className="data-table w-full text-left text-sm">
            <caption className="bg-card p-4 text-left text-xs leading-6 text-muted-foreground">
              Усі внески факторів у бал. Внески показано у внутрішній шкалі моделі: «+» підвищує бал, «−» знижує. Якщо
              значення відсутнє, модель використовує підставлене типове значення, а це не спостережений факт.
            </caption>
            <thead className="text-xs text-muted-foreground">
              <tr>
                <th scope="col" className="py-2 font-semibold">
                  Фактор
                </th>
                <th scope="col" className="py-2 font-semibold">
                  Значення
                </th>
                <th scope="col" className="py-2 text-right font-semibold">
                  Внесок
                </th>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.feature} className="border-t border-border align-top">
                  <th scope="row" className="py-2 pr-3 font-normal">
                    {INDICATOR_LABELS[item.feature] ?? item.label}
                    <FactorAbout item={item} />
                    {!item.observed && (
                      <span className="block text-xs text-muted-foreground">
                        Значення не знайдено, модель підставила типове
                      </span>
                    )}
                  </th>
                  <td className="py-2 pr-3">
                    <FactorRawValue item={item} />
                  </td>
                  <td
                    className={cn(
                      'numeric-cell font-medium',
                      item.contribution > 0
                        ? 'risk-text-up'
                        : item.contribution < 0
                          ? 'risk-text-down'
                          : 'text-muted-foreground',
                    )}
                  >
                    {formatLogOdds(item.contribution)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function FactorRawValue({ item }: { item: Contribution }) {
  if (item.raw_value === null) return <span className="text-muted-foreground">Значення не збережене</span>
  const value = describeFactorValue(item.feature, item.raw_value)
  return value.code ? (
    <code className="code-chip" title="Код з відкритих даних Prozorro">
      {value.text}
    </code>
  ) : (
    <>{value.text}</>
  )
}

function effectText(item: Contribution): string {
  const base =
    item.contribution > 0
      ? 'У цій процедурі фактор підвищив бал, тобто зробив її більш схожою на випадки з порушеннями.'
      : item.contribution < 0
        ? 'У цій процедурі фактор знизив бал, тобто зробив її менш схожою на такі випадки.'
        : 'У цій процедурі фактор не змінив бал.'
  return item.observed
    ? base
    : `${base} Значення не знайдено, тому це вплив типового значення, а не факту про процедуру.`
}

/** Пояснення фактора простою мовою: що це, чому може вказувати на відхилення і як вплинув саме тут. */
function FactorAbout({ item }: { item: Contribution }) {
  const help = FACTOR_HELP[item.feature]
  if (!help) return null
  return (
    <details className="mt-1 text-xs text-muted-foreground">
      <summary className="cursor-pointer py-1 text-primary">Про цей фактор</summary>
      <div className="mt-1 space-y-1.5 leading-5">
        <p>
          <span className="font-semibold text-foreground">Що це. </span>
          {help.what}
        </p>
        <p>
          <span className="font-semibold text-foreground">Чому це важливо. </span>
          {help.why}
        </p>
        <p>
          <span className="font-semibold text-foreground">Як вплинуло тут. </span>
          {effectText(item)}
        </p>
      </div>
    </details>
  )
}
