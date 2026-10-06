import { AlertTriangle } from 'lucide-react'
import type { components } from '@/lib/api/schema'
import {
  formatLogOdds,
  isAdditive,
  linkReproducesScore,
  sortByImpact,
} from './contributions'

type Explanation = components['schemas']['Explanation']

// Числові значення ознак показуємо з українським роздільником; рядкові суми лишаються як опубліковано.
const rawNumber = new Intl.NumberFormat('uk-UA', { maximumFractionDigits: 4 })

const score = new Intl.NumberFormat('uk-UA', {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
})

/** Розклад балу в log-odds: графік лише наочний, таблиця несе ту саму інформацію для читачів з екранним доступом. */
export function ExplanationChart({
  explanation,
}: {
  explanation: Explanation
}) {
  const items = sortByImpact(explanation.contributions)
  const maxAbs = Math.max(
    ...items.map(({ contribution }) => Math.abs(contribution)),
    0,
  )
  const consistent =
    isAdditive(explanation) &&
    linkReproducesScore(explanation.raw_score, explanation.score)

  return (
    <div className="space-y-5">
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
        <dt className="text-muted-foreground">Базова оцінка моделі</dt>
        <dd className="tabular-nums">
          {formatLogOdds(explanation.base_value)}
        </dd>
        <dt className="text-muted-foreground">Сумарний логіт</dt>
        <dd className="tabular-nums">{formatLogOdds(explanation.raw_score)}</dd>
        <dt className="text-muted-foreground">Бал пріоритету</dt>
        <dd className="font-semibold tabular-nums">
          {score.format(Number(explanation.score))}
        </dd>
      </dl>

      {!consistent && (
        <div
          role="alert"
          aria-label="Пояснення не відтворює бал"
          className="flex gap-3 rounded-xl border border-attention/30 bg-attention-soft p-4 text-sm leading-6"
        >
          <AlertTriangle
            aria-hidden="true"
            className="mt-1 size-4 shrink-0 text-attention"
          />
          <p>
            Пояснення не відтворює бал. Внески не показуються як причини, доки
            розбіжність не перевірено.
          </p>
        </div>
      )}

      {consistent && (
        <ul aria-hidden="true" className="space-y-2">
          {items.map((item) => {
            const width =
              maxAbs === 0 ? 0 : (Math.abs(item.contribution) / maxAbs) * 50
            const positive = item.contribution >= 0
            return (
              <li key={item.feature} className="relative h-6 rounded bg-muted">
                <span className="absolute left-1/2 top-0 h-full w-px bg-border" />
                <span
                  className={`absolute top-0 h-full rounded ${positive ? 'bg-attention' : 'bg-primary'}`}
                  style={
                    positive
                      ? { left: '50%', width: `${width}%` }
                      : { right: '50%', width: `${width}%` }
                  }
                />
              </li>
            )
          })}
        </ul>
      )}

      {consistent && (
        <table className="w-full text-left text-sm">
          <caption className="mb-2 text-left text-xs text-muted-foreground">
            Внески в log-odds: додатні підвищують бал, від’ємні знижують. Сума
            внесків з базовою оцінкою дає сумарний логіт.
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
              <tr
                key={item.feature}
                className="border-t border-border align-top"
              >
                <th scope="row" className="py-2 pr-3 font-normal">
                  {item.label}
                  <span className="block text-xs text-muted-foreground">
                    {item.observed ? 'спостережено' : 'імпутовано'}
                  </span>
                </th>
                <td className="py-2 pr-3">
                  {typeof item.raw_value === 'number'
                    ? rawNumber.format(item.raw_value)
                    : item.raw_value !== null
                      ? item.raw_value
                      : (item.raw_unavailable_reason ??
                        'Значення не збережено')}
                </td>
                <td className="py-2 text-right tabular-nums">
                  {formatLogOdds(item.contribution)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}
