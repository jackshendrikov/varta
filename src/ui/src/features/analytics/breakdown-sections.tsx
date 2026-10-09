import { useDictionary } from '@/features/tenders/dictionary'
import { formatPercent } from '@/features/tenders/format'
import { formatCount } from '@/lib/format'
import { RankedBars } from './analytics-charts'
import { cpvLabel, disclosureName, distinctDenominators, share, sortGroups } from './chart-data'
import { AmountCell, LoadStatus } from './load-status'
import { useStatsPages, type StatsComparison } from './use-stats'

const CHART_LIMIT = 12

/**
 * Розділи CPV (дивізіони з двох цифр): завантажуються всі сторінки, сортування за кількістю лише
 * після повного завантаження. Назви розділів беруться зі словника публікації; без назви лишається код.
 */
export function CpvSection({ datasetId, comparison }: { datasetId: string; comparison: StatsComparison }) {
  const cpv = useStatsPages('cpv', datasetId, comparison)
  const dictionary = useDictionary()
  const rows = cpv.complete ? sortGroups(cpv.groups) : cpv.groups
  const denominators = distinctDenominators(rows)
  const singleDenominator = denominators.length === 1 ? (denominators[0] ?? null) : null
  const withDisclosure = comparison === 'all'

  return (
    <section aria-labelledby="cpv-title" className="space-y-4">
      <h2 id="cpv-title" className="text-lg font-semibold">
        Розділи CPV
      </h2>
      <p className="text-sm text-muted-foreground">
        Розділ CPV це перші дві цифри коду предмета закупівлі за єдиним закупівельним словником.{' '}
        {comparison === 'comparable' ? 'Порівнянна сукупність: обов’язкове розкриття.' : 'Усі режими розкриття.'}
      </p>
      <LoadStatus stats={cpv} noun="розділи CPV" />
      {rows.length > 0 && (
        <>
          {singleDenominator !== null && (
            <p className="text-xs text-muted-foreground">
              Частку кожного рядка пораховано від {formatCount(singleDenominator)} процедур обраної сукупності, тому
              частки не складаються в підсумок.
            </p>
          )}
          {cpv.complete && (
            <RankedBars
              label={`Найбільші розділи CPV за кількістю процедур, до ${CHART_LIMIT}`}
              unit="Процедур"
              rows={rows.slice(0, CHART_LIMIT).map((group) => {
                const name = dictionary.cpvDivisionName(group.key)
                return {
                  // Розкриття стоїть перед назвою: довга назва скорочується на графіку, а режим має лишитися видимим.
                  label: withDisclosure
                    ? [cpvLabel(group.key), disclosureName(group.disclosure), name].filter(Boolean).join(' · ')
                    : cpvLabel(group.key, name),
                  count: group.count,
                }
              })}
            />
          )}
          <div role="region" tabIndex={0} aria-label="Розділи CPV, таблиця" className="overflow-x-auto">
            <table aria-label="Розділи CPV" className="data-table w-full text-sm">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th scope="col" className="py-2 pr-4">
                    Розділ CPV
                  </th>
                  {withDisclosure && (
                    <th scope="col" className="py-2 pr-4">
                      Розкриття
                    </th>
                  )}
                  <th scope="col" className="py-2 pr-4">
                    Процедур
                  </th>
                  {singleDenominator !== null && (
                    <th scope="col" className="py-2 pr-4">
                      Частка
                    </th>
                  )}
                  <th scope="col" className="py-2 pr-4">
                    Очікувана вартість
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((group) => (
                  <tr key={`${group.key}|${group.disclosure}`} className="border-t">
                    <th scope="row" className="py-2 pr-4 text-left font-normal">
                      <CpvName code={group.key} name={dictionary.cpvDivisionName(group.key)} />
                    </th>
                    {withDisclosure && <td className="py-2 pr-4">{disclosureName(group.disclosure)}</td>}
                    <td className="py-2 pr-4">{formatCount(group.count)}</td>
                    {singleDenominator !== null && (
                      <td className="py-2 pr-4">{formatShare(share(group.count, singleDenominator))}</td>
                    )}
                    <td className="py-2 pr-4">
                      <AmountCell amount={group.amount} coverage={group.coverage} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}

const DISCLOSURE_NOTES: Record<string, string> = {
  mandatory: 'Порівнянна сукупність: розкриття обов’язкове.',
  voluntary: 'Самовідібрана сукупність: розкриття добровільне, тож вона неповна за побудовою.',
  deferred: 'Сукупність неповна: звіти відкладено законом; у часових порівняннях не використовується.',
}

/** Розподіл за режимом розкриття: окремий явно підписаний блок із усіма режимами. */
export function DisclosureSection({ datasetId }: { datasetId: string }) {
  const disclosure = useStatsPages('disclosure', datasetId, 'all')
  const rows = disclosure.groups
  const denominators = distinctDenominators(rows)
  const denominator = denominators.length === 1 ? (denominators[0] ?? null) : null

  return (
    <section aria-labelledby="disclosure-title" className="space-y-4">
      <h2 id="disclosure-title" className="text-lg font-semibold">
        Режими розкриття: усі процедури
      </h2>
      <p className="text-sm text-muted-foreground">
        Цей блок завжди показує всі режими розкриття, незалежно від вибраної вище сукупності. Режими відрізняються
        повнотою даних, тому їх не можна порівнювати за часом як одну сукупність.
      </p>
      <LoadStatus stats={disclosure} noun="режими розкриття" />
      {rows.length > 0 && (
        <>
          {denominator !== null && (
            <p className="text-xs text-muted-foreground">
              Частка рахується від {formatCount(denominator)} усіх завершених процедур у гривнях.
            </p>
          )}
          <RankedBars
            label="Кількість процедур за режимом розкриття"
            unit="Процедур"
            rows={rows.map((group) => ({ label: disclosureName(group.disclosure), count: group.count }))}
          />
          <div role="region" tabIndex={0} aria-label="Режими розкриття, таблиця" className="overflow-x-auto">
            <table aria-label="Режими розкриття" className="data-table w-full text-sm">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th scope="col" className="py-2 pr-4">
                    Розкриття
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Процедур
                  </th>
                  {denominator !== null && (
                    <th scope="col" className="py-2 pr-4">
                      Частка
                    </th>
                  )}
                  <th scope="col" className="py-2 pr-4">
                    Очікувана вартість
                  </th>
                  <th scope="col" className="py-2 pr-4">
                    Примітка
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((group) => (
                  <tr key={group.disclosure} className="border-t">
                    <th scope="row" className="py-2 pr-4 text-left font-normal">
                      {disclosureName(group.disclosure)}
                    </th>
                    <td className="py-2 pr-4">{formatCount(group.count)}</td>
                    {denominator !== null && (
                      <td className="py-2 pr-4">{formatShare(share(group.count, denominator))}</td>
                    )}
                    <td className="py-2 pr-4">
                      <AmountCell amount={group.amount} coverage={group.coverage} />
                    </td>
                    <td className="py-2 pr-4 text-xs text-muted-foreground">
                      {DISCLOSURE_NOTES[group.disclosure] ?? 'Режим розкриття не описано.'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}

/** Код розділу як код, поруч людська назва; невідомий розділ підписано словами. */
function CpvName({ code, name }: { code: string; name: string | null }) {
  if (code === 'unknown') return <>{cpvLabel(code)}</>
  return (
    <span className="inline-flex min-w-[16rem] items-baseline gap-2">
      <code className="code-chip shrink-0">{code}</code>
      {name && <span>{name}</span>}
    </span>
  )
}

function formatShare(value: number | null): string {
  return value === null ? 'Немає даних' : formatPercent(value)
}
