import { FACTOR_HELP, isFlagRaised } from '@/features/tenders/factor-help'
import type { components } from '@/lib/api/schema'

type Contribution = components['schemas']['Contribution']
type Band = components['schemas']['PriorityBand']

const MAX_REASONS = 3

const HEADLINES: Record<Band | 'none', string> = {
  A:
    'Ця процедура входить до групи найвищого пріоритету серед процедур близької суми: за ознаками вона найбільше ' +
    'нагадує випадки, де аудитори знаходили порушення.',
  B:
    'Ця процедура належить до групи середнього пріоритету серед процедур близької суми: вона частково нагадує ' +
    'випадки, де аудитори знаходили порушення.',
  C:
    'Ця процедура належить до групи нижчого пріоритету серед процедур близької суми: вона слабше нагадує випадки, ' +
    'де аудитори знаходили порушення.',
  none:
    'Модель оцінила цю процедуру, але групу пріоритету для неї не визначено: бал показує, наскільки вона нагадує ' +
    'випадки, де аудитори знаходили порушення.',
}

const TOP_1PCT = ' Вона входить до верхнього 1% серед процедур близької суми.'

export type Verdict = {
  headline: string
  // null, поки пояснення не завантажене або не відтворює бал; порожній рядок не використовується.
  reasons: string | null
}

/**
 * Причини, які підняли бал: лише спостережені фактори з додатним внеском, що мають людську назву.
 * Прапорці беруться лише коли вони справді виявлені, щоб не вигадувати причину з відсутності ознаки.
 */
export function topReasons(contributions: readonly Contribution[]): string[] {
  const reasons: string[] = []
  const ranked = [...contributions].sort(
    (left, right) => right.contribution - left.contribution || left.feature.localeCompare(right.feature),
  )
  for (const item of ranked) {
    if (item.contribution <= 0 || !item.observed) continue
    const reason = FACTOR_HELP[item.feature]?.reason
    if (!reason || !isFlagRaised(item.feature, item.raw_value)) continue
    if (reasons.includes(reason)) continue
    reasons.push(reason)
    if (reasons.length === MAX_REASONS) break
  }
  return reasons
}

/** Короткий висновок для людини: група й причини з реальних внесків; застереження про бал стоїть поруч у позначці. */
export function buildVerdict({
  band,
  top1pct,
  contributions,
}: {
  band: Band | null | undefined
  top1pct: boolean | null | undefined
  // null означає, що пояснення недоступне або не відтворює бал, тож причини не називаються.
  contributions: readonly Contribution[] | null
}): Verdict {
  // Група A і є верхнім 1%, тож повтор про 1% додається лише для інших груп.
  const headline = HEADLINES[band ?? 'none'] + (top1pct && band !== 'A' ? TOP_1PCT : '')
  if (contributions === null) return { headline, reasons: null }
  const reasons = topReasons(contributions)
  return {
    headline,
    reasons:
      reasons.length > 0
        ? `Найбільше підвищили бал: ${reasons.join('; ')}.`
        : 'Жоден фактор окремо не підвищив бал настільки, щоб його можна було назвати причиною; ' +
          'деталі наведено в поясненні бала нижче.',
  }
}
