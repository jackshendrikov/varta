import '@/styles/risk.css'

export type RiskTone = 'low' | 'medium' | 'high' | 'critical' | 'neutral' | 'info'

/** Клас кольору з теми; значення завжди дублюється текстовою міткою, колір лише доповнює її. */
export function riskToneClass(tone: RiskTone): string {
  return `risk-${tone}`
}
