import type { Dictionary } from './dictionary'

/** Бал зберігається рядком з 9 знаками; для показу достатньо трьох. */
export function formatScore(score: string): string {
  return Number(score).toLocaleString('uk-UA', {
    minimumFractionDigits: 3,
    maximumFractionDigits: 3,
  })
}

export function formatPercent(share: number): string {
  const percent = share * 100
  // Дві цифри після коми, щоб частка трохи вище 1% не виглядала як «1%».
  if (percent > 0 && percent < 0.01) return 'менше 0,01%'
  return `${percent.toLocaleString('uk-UA', { maximumFractionDigits: 2 })}%`
}

type TenderNaming = { title?: string | null; cpv?: string | null; code: string }

/**
 * Заголовок процедури: назва з даних, а без неї унікальний публічний код закупівлі (UA-...).
 * Назва категорії CPV спільна для тисяч процедур, тому заголовком не буває.
 */
export function tenderTitle(tender: TenderNaming): string {
  return tender.title || tender.code
}

/** Предмет закупівлі: назва за словником CPV, а без назви сам код CPV. */
export function tenderSubject(tender: TenderNaming, names?: Pick<Dictionary, 'cpvName'>): string | null {
  const name = names?.cpvName(tender.cpv)
  if (name) return name
  return tender.cpv ? `CPV ${tender.cpv}` : null
}

/** Підрядок під заголовком: код, якщо заголовком стала назва, і предмет закупівлі. */
export function tenderSubline(tender: TenderNaming, names?: Pick<Dictionary, 'cpvName'>): string[] {
  return [tender.title ? tender.code : null, tenderSubject(tender, names)].filter(
    (part): part is string => part !== null,
  )
}
