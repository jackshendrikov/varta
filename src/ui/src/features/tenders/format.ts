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
