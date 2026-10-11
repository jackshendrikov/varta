import { useId } from 'react'
import { Link } from 'react-router'
import { ArrowRight, ArrowUpRight, ChevronRight } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import type { components } from '@/lib/api/schema'
import { cn } from '@/lib/utils'
import { tenderPageHref } from '@/features/tenders/links'
import { riskToneClass } from '@/features/tenders/risk-tone'
import { LEVELS, RULES, explainRule, type IndicatorLevel, type RuleCode } from './rules'

type Rule = components['schemas']['WatchlistRule']

/** Рівень черги текстом; колір лише доповнює мітку. */
export function LevelBadge({ level, className }: { level: IndicatorLevel; className?: string }) {
  return (
    <Badge className={cn('text-sm whitespace-nowrap', riskToneClass(LEVELS[level].tone), className)}>
      Рівень {LEVELS[level].label}
    </Badge>
  )
}

/** Код правила поруч із назвою: код потрібен для фільтра, назва й пояснення для читача. */
export function RuleCodeBadge({ code }: { code: RuleCode }) {
  return <Badge className={cn('min-w-9 justify-center font-mono', riskToneClass('info'))}>{code}</Badge>
}

const THRESHOLD_RULES: readonly RuleCode[] = ['I1', 'I2']

/** Бал навчено на висновках аудиторів, тож правила порога й бал можуть розходитися; читач має це бачити поруч. */
export function ThresholdScoreNote({ rules }: { rules: Rule[] }) {
  if (!rules.some((rule) => THRESHOLD_RULES.includes(rule.code))) return null
  return (
    <p role="note" className="rounded-lg bg-muted p-3 text-xs leading-6 text-muted-foreground">
      <span className="font-semibold text-foreground">Бал і правила порога незалежні.</span> Модель навчена на висновках
      аудиторів і не підвищує бал за близькість суми до порога: у поясненні бала ця ознака може навіть його знижувати.
      Причини пріоритету дивіться в поясненні бала.
    </p>
  )
}

/** Спрацьовані правила з поясненням із даних кожного правила. */
export function RuleList({ rules, label = 'Спрацьовані правила' }: { rules: Rule[]; label?: string }) {
  if (rules.length === 0) return null
  return (
    <ul aria-label={label} className="space-y-2.5">
      {rules.map((rule) => (
        <li key={rule.code} className="flex items-start gap-2.5">
          <RuleCodeBadge code={rule.code} />
          <div className="min-w-0 space-y-0.5">
            <p className="text-sm font-semibold leading-6">{RULES[rule.code].name}</p>
            <p className="text-xs leading-5 text-muted-foreground">{explainRule(rule)}</p>
            {rule.series && rule.series.member_ids.length > 0 && (
              <details className="group/series pt-1 text-xs">
                <summary
                  className={cn(
                    'flex min-h-8 w-fit cursor-pointer list-none items-center gap-1.5 font-semibold text-primary',
                    '[&::-webkit-details-marker]:hidden',
                  )}
                >
                  <ChevronRight
                    aria-hidden="true"
                    className="size-3.5 transition-transform group-open/series:rotate-90"
                  />
                  <span>Процедури серії</span>
                  <span
                    aria-hidden="true"
                    className="rounded-md bg-muted px-1.5 py-0.5 text-[10px] tabular-nums text-muted-foreground"
                  >
                    {rule.series.member_ids.length}
                  </span>
                </summary>
                <ul aria-label="Процедури серії" className="grid gap-1.5 pb-1 pt-0.5 sm:grid-cols-2 xl:grid-cols-3">
                  {rule.series.member_ids.map((id, index) => (
                    <li key={id} className="min-w-0">
                      <Link
                        to={tenderPageHref(id)}
                        title={id}
                        className={cn(
                          'group/member flex min-h-8 items-center gap-2 rounded-md border border-border',
                          'bg-muted/30 px-2 text-primary transition-colors hover:border-primary/30 hover:bg-muted',
                        )}
                      >
                        <span aria-hidden="true" className="shrink-0 text-[10px] tabular-nums text-muted-foreground">
                          {index + 1}
                        </span>
                        <span className="min-w-0 flex-1 truncate font-mono text-[11px]">{id}</span>
                        <ArrowUpRight
                          aria-hidden="true"
                          className="size-3.5 shrink-0 text-muted-foreground group-hover/member:text-primary"
                        />
                      </Link>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        </li>
      ))}
    </ul>
  )
}

/** Правила з невідомим станом: їх не показано як «не спрацювало». */
export function UnknownRules({ codes }: { codes: RuleCode[] }) {
  if (codes.length === 0) return null
  const names = codes.map((code) => `${RULES[code].name.toLocaleLowerCase('uk-UA')} (${code})`).join(', ')
  return <p className="text-xs leading-5 text-muted-foreground">Стан невідомий, бракує даних: {names}.</p>
}

/** Рівень предметних правил процедури без бала; членство в черзі залежить від її області. */
export function QueuePlacement({
  level,
  rules,
}: {
  level: IndicatorLevel | null | undefined
  rules: Rule[] | undefined
}) {
  const titleId = useId()
  if (level == null) {
    return <p className="text-sm leading-6 text-muted-foreground">Рівень предметних індикаторів не визначено.</p>
  }
  return (
    <section aria-labelledby={titleId} className="space-y-3 rounded-lg border border-border p-3 sm:p-4">
      <h3 id={titleId} className="text-sm font-semibold">
        Рівень предметних індикаторів
      </h3>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <LevelBadge level={level} />
        <span className="text-sm leading-6">{LEVELS[level].meaning}</span>
      </div>
      <RuleList rules={rules ?? []} />
      <p className="text-xs leading-5 text-muted-foreground">
        Рівень лише впорядковує перегляд. Правило описує процедуру й саме по собі не доводить порушення.
      </p>
      <Link
        to={`/watchlist?level=${level}`}
        className="inline-flex min-h-11 items-center gap-1 text-sm font-semibold text-primary"
      >
        Переглянути чергу рівня {LEVELS[level].label} <ArrowRight aria-hidden="true" className="size-4" />
      </Link>
    </section>
  )
}
