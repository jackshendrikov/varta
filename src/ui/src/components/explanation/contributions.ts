import type { components } from '@/lib/api/schema'

type Contribution = components['schemas']['Contribution']
type Explanation = Pick<
  components['schemas']['Explanation'],
  'base_value' | 'raw_score' | 'contributions'
>

// Допуск адитивності відносний: JSON зберігає float64 точно, тож розбіжність — ознака помилки розкладки.
const ADDITIVITY_TOLERANCE = 1e-9
// Бал зберігається з 9 знаками, тому порівняння з sigmoid(raw_score) допускає його округлення.
const SCORE_TOLERANCE = 1e-6

const logOdds = new Intl.NumberFormat('uk-UA', {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
})

/** Сортує внески за силою впливу; знак не важливий, тож сильні від’ємні внески не губляться внизу. */
export function sortByImpact(items: readonly Contribution[]): Contribution[] {
  return [...items].sort(
    (left, right) =>
      Math.abs(right.contribution) - Math.abs(left.contribution) ||
      left.feature.localeCompare(right.feature),
  )
}

/** Перевіряє base + сума внесків = raw_score; якщо ні, розкладку не можна показувати як пояснення. */
export function isAdditive(explanation: Explanation): boolean {
  const sum = explanation.contributions.reduce(
    (total, item) => total + item.contribution,
    explanation.base_value,
  )
  const scale = Math.max(1, Math.abs(explanation.raw_score))
  return Math.abs(sum - explanation.raw_score) <= ADDITIVITY_TOLERANCE * scale
}

/** Перевіряє, що опублікований бал відтворюється застосуванням sigmoid до raw_score. */
export function linkReproducesScore(rawScore: number, score: string): boolean {
  const probability = 1 / (1 + Math.exp(-rawScore))
  return Math.abs(probability - Number(score)) <= SCORE_TOLERANCE
}

/** Показує внесок у log-odds зі знаком; мінус — типографський, щоб не зливався з дефісом. */
export function formatLogOdds(value: number): string {
  if (value === 0) return logOdds.format(0)
  const sign = value > 0 ? '+' : '−'
  return `${sign}${logOdds.format(Math.abs(value))}`
}
