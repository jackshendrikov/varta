import type { components } from '@/lib/api/schema'
import { formatMoney } from '@/lib/format'
import { formatPercent } from '@/features/tenders/format'
import type { RiskTone } from '@/features/tenders/risk-tone'

export type RuleCode = components['schemas']['RuleCode']
export type IndicatorLevel = components['schemas']['IndicatorLevel']
type Rule = components['schemas']['WatchlistRule']
type RuleStates = components['schemas']['WatchlistRuleStates']

// Параметри набору правил; API віддає лише версію набору, тож межі для підписів зафіксовано тут.
const HHI_MIN = '0,25'
const MIN_BUYER_PROCEDURES = 5
const PAIR_MIN = 3

/** Людські назви й визначення правил; назва з API містить «1 %» і службові формулювання, тому не показується. */
export const RULES: Record<RuleCode, { name: string; definition: string }> = {
  I1: {
    name: 'Серія досягає порога',
    definition:
      'Процедури одного замовника з тим самим постачальником і тим самим предметом (CPV з 5 цифр) за 30 днів ' +
      'разом досягають порога, якого жоден договір окремо не досягає.',
  },
  I2: {
    name: 'Сума в межах 1% під порогом',
    definition: 'Очікувана вартість лежить у смузі 1% нижче найближчого порога.',
  },
  I3: {
    name: 'Концентрація витрат замовника',
    definition:
      `За рік до процедури витрати замовника зосереджені в небагатьох постачальників: індекс концентрації від ` +
      `${HHI_MIN}, якщо замовник мав щонайменше ${MIN_BUYER_PROCEDURES} процедур за цей час.`,
  },
  I4: {
    name: 'Повторна пара з постачальником',
    definition: `Замовник і постачальник уклали щонайменше ${PAIR_MIN} договори за рік до процедури.`,
  },
}

export const RULE_CODES = Object.keys(RULES) as RuleCode[]

/** Рівень описує поєднання правил і лише впорядковує перегляд; колір доповнює текстову мітку. */
export const LEVELS: Record<IndicatorLevel, { label: string; meaning: string; tone: RiskTone }> = {
  1: { label: 'I-1', meaning: 'Правило порога разом із правилом постачальників', tone: 'high' },
  2: { label: 'I-2', meaning: 'Лише правило порога', tone: 'medium' },
  3: { label: 'I-3', meaning: 'Лише правило постачальників', tone: 'neutral' },
}

/** Українська форма іменника за числом: 1 процедура, 2 процедури, 5 процедур, 21 процедура. */
export function plural(count: number, one: string, few: string, many: string): string {
  const mod10 = count % 10
  const mod100 = count % 100
  if (mod10 === 1 && mod100 !== 11) return one
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few
  return many
}

/** Частка порога у відсотках; зрізається вниз, щоб сума під порогом не показувалася як 100%. */
export function formatShareOfThreshold(ratio: number): string {
  const percent = Math.floor(ratio * 1000 + 1e-6) / 10
  return `${percent.toLocaleString('uk-UA', { maximumFractionDigits: 1 })}%`
}

function formatIndex(value: number): string {
  return value.toLocaleString('uk-UA', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
}

function explainSeries(rule: Rule): string {
  const series = rule.series
  const threshold = rule.threshold?.threshold ?? null
  if (!series) {
    return 'Сума серії досягає порога, хоча жоден договір окремо його не досягає; склад серії в даних не визначено.'
  }
  const count = series.n_members
  const head =
    count == null ? 'Серія процедур' : `Серія з ${count} ${plural(count, 'процедури', 'процедур', 'процедур')}`
  const total = series.total ? ` на ${formatMoney(series.total)}` : ''
  const limit = threshold ? ` ${formatMoney(threshold)}` : ''
  return `${head}${total} досягає порога${limit}, хоча жоден договір окремо його не досягає.`
}

function explainBand(rule: Rule): string {
  const threshold = rule.threshold?.threshold ?? null
  const ratio = rule.threshold?.value_to_threshold_ratio ?? null
  if (threshold && ratio !== null) {
    return `Очікувана вартість становить ${formatShareOfThreshold(ratio)} порога ${formatMoney(threshold)}.`
  }
  return threshold
    ? `Очікувана вартість лежить у межах 1% під порогом ${formatMoney(threshold)}.`
    : 'Очікувана вартість лежить у межах 1% під найближчим порогом.'
}

function explainConcentration(rule: Rule): string {
  const buyer = rule.buyer
  const parts: string[] = []
  if (buyer?.hhi != null) parts.push(`індекс концентрації ${formatIndex(buyer.hhi)} (правило від ${HHI_MIN})`)
  if (buyer?.top_supplier_share != null) {
    parts.push(`найбільший постачальник отримав ${formatPercent(buyer.top_supplier_share)} витрат замовника`)
  }
  if (buyer?.procedures_365d != null) {
    const count = buyer.procedures_365d
    parts.push(`${count} ${plural(count, 'процедура', 'процедури', 'процедур')} замовника`)
  }
  return parts.length === 0 ? RULES.I3.definition : `За рік до процедури: ${parts.join(', ')}.`
}

function explainPair(rule: Rule): string {
  const count = rule.pair?.prior_count_365d
  if (count == null) return RULES.I4.definition
  const censored = rule.pair?.censored === true
  const contracts = plural(count, 'попередній договір', 'попередні договори', 'попередніх договорів')
  const text =
    `Замовник і постачальник уклали ${censored ? 'щонайменше ' : ''}${count} ${contracts} ` +
    `за рік до процедури (правило від ${PAIR_MIN}).`
  return censored ? `${text} Частина року припала на відкладене оприлюднення, тож договорів могло бути більше.` : text
}

/** Пояснення спрацювання з даних правила; без даних - визначення правила, а не вигадані числа. */
export function explainRule(rule: Rule): string {
  switch (rule.code) {
    case 'I1':
      return explainSeries(rule)
    case 'I2':
      return explainBand(rule)
    case 'I3':
      return explainConcentration(rule)
    case 'I4':
      return explainPair(rule)
  }
}

/** Правила, стан яких невідомий; вони не рахуються ні спрацьованими, ні неспрацьованими. */
export function unknownRules(states: RuleStates): RuleCode[] {
  return RULE_CODES.filter((code) => states[code.toLowerCase() as keyof RuleStates] === 'unknown')
}
