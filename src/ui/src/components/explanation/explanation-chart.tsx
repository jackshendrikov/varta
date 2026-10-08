import { AlertTriangle } from 'lucide-react'
import type { components } from '@/lib/api/schema'
import { formatLogOdds, isAdditive, linkReproducesScore, sortByImpact } from './contributions'
import { INDICATOR_LABELS } from '@/features/tenders/indicator-labels'
import { cn } from '@/lib/utils'

type Explanation = components['schemas']['Explanation']

// Числові значення ознак показуємо з українським роздільником; рядкові суми лишаються як опубліковано.
const rawNumber = new Intl.NumberFormat('uk-UA', { maximumFractionDigits: 4 })

const score = new Intl.NumberFormat('uk-UA', {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
})

/** Розклад балу в log-odds: графік лише наочний, таблиця несе ту саму інформацію для читачів з екранним доступом. */
export function ExplanationChart({ explanation }: { explanation: Explanation }) {
  const items = sortByImpact(explanation.contributions)
  const maxAbs = Math.max(...items.map(({ contribution }) => Math.abs(contribution)), 0)
  const consistent = isAdditive(explanation) && linkReproducesScore(explanation.raw_score, explanation.score)

  return (
    <div className="space-y-5">
      <p className="text-sm leading-7 text-muted-foreground">
        Нижче — фактори, які найбільше вплинули на бал. Бурштинові смуги підвищують пріоритет перевірки, зелені
        знижують. Довжина смуги показує силу впливу, а не ймовірність порушення.
      </p>
      <details className="rounded-lg border border-border bg-muted/40 px-4 text-sm">
        <summary className="min-h-11 py-3 font-medium">Технічний розрахунок бала</summary>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 pb-4 text-sm">
          <dt className="text-muted-foreground">Базова оцінка моделі</dt>
          <dd className="tabular-nums">{formatLogOdds(explanation.base_value)}</dd>
          <dt className="text-muted-foreground">Сумарний логіт</dt>
          <dd className="tabular-nums">{formatLogOdds(explanation.raw_score)}</dd>
          <dt className="text-muted-foreground">Внутрішнє значення моделі</dt>
          <dd className="font-semibold tabular-nums">{score.format(Number(explanation.score))}</dd>
        </dl>
        <p className="pb-4 text-xs leading-6 text-muted-foreground">
          Логіт — внутрішня шкала моделі. До базової оцінки додаються внески факторів; підсумок перетворюється на
          внутрішнє значення від 0 до 1, яке не є ймовірністю.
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
        <ul aria-label="Найвпливовіші фактори" className="space-y-4 rounded-xl border border-border p-4">
          {items.slice(0, 6).map((item) => {
            const width = maxAbs === 0 ? 0 : (Math.abs(item.contribution) / maxAbs) * 50
            const positive = item.contribution >= 0
            return (
              <li key={item.feature} className="space-y-2">
                <div className="flex items-start justify-between gap-3 text-xs">
                  <span className="font-medium leading-5">{INDICATOR_LABELS[item.feature] ?? item.label}</span>
                  <span className={`shrink-0 tabular-nums ${positive ? 'text-attention' : 'text-primary'}`}>
                    {formatLogOdds(item.contribution)}
                  </span>
                </div>
                <div aria-hidden="true" className="relative h-2.5 rounded-full bg-muted">
                  <span className="absolute left-1/2 top-0 h-full w-px bg-border" />
                  <span
                    className={`absolute top-0 h-full rounded-full ${positive ? 'bg-attention' : 'bg-primary'}`}
                    style={positive ? { left: '50%', width: `${width}%` } : { right: '50%', width: `${width}%` }}
                  />
                </div>
              </li>
            )
          })}
        </ul>
      )}

      {consistent && (
        <div role="region" tabIndex={0} aria-label="Внески факторів у бал" className="table-frame">
          <table className="data-table w-full text-left text-sm">
            <caption className="bg-card p-4 text-left text-xs leading-6 text-muted-foreground">
              Усі внески факторів у бал. Внески показано у внутрішній шкалі моделі (log-odds): «+» підвищує бал, «−»
              знижує. Якщо значення відсутнє, модель використовує підставлене значення — це не спостережений факт.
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
                    {INDICATOR_LABELS[item.feature] && (
                      <details className="mt-1 text-xs text-muted-foreground">
                        <summary className="cursor-pointer py-1 text-primary">Про цей фактор</summary>
                        <p className="mt-1 leading-5">{item.label}</p>
                      </details>
                    )}
                    <span className="block text-xs text-muted-foreground">
                      {item.observed ? 'Спостережене значення' : 'Підставлено моделлю (імпутовано)'}
                    </span>
                  </th>
                  <td className="py-2 pr-3">
                    {typeof item.raw_value === 'number'
                      ? rawNumber.format(item.raw_value)
                      : item.raw_value !== null
                        ? item.raw_value
                        : (item.raw_unavailable_reason ?? 'Значення не збережено')}
                  </td>
                  <td
                    className={cn(
                      'numeric-cell font-medium',
                      item.contribution > 0
                        ? 'text-attention'
                        : item.contribution < 0
                          ? 'text-primary'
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
