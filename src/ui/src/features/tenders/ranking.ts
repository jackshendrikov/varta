import type { components } from '@/lib/api/schema'

type Ranking = components['schemas']['Ranking']

type WithRanking = { ranking?: Ranking | null } | null | undefined

const SHARE_FORMAT = new Intl.NumberFormat('uk-UA', { minimumFractionDigits: 1, maximumFractionDigits: 1 })

/** Публікація без розбиття на групи схожих закупівель позначена явно; відсутність ознаки групи не вимикає. */
export function isStratified(meta: WithRanking): boolean {
  return meta?.ranking?.stratified !== false
}

/** Частка каталогу без модельного бала; `null`, якщо покриття не виміряне. */
export function formatUnscoredShare(meta: WithRanking): string | null {
  const scored = meta?.ranking?.scored_share
  if (scored === null || scored === undefined || !Number.isFinite(scored)) return null
  const unscored = Math.min(1, Math.max(0, 1 - scored))
  return `${SHARE_FORMAT.format(unscored * 100)}%`
}
